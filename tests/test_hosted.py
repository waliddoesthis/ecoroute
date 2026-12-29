"""A gateway hosted for others: access keys and each caller's own provider keys."""

import logging

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ecoroute.gateway import AnthropicBackend, EchoBackend, OpenAICompatibleBackend, create_app
from ecoroute.gateway.anthropic import oauth_credential
from ecoroute.predictors import ModelMeanPredictor
from ecoroute.service import EcoRoute

PROVIDERS = {
    "openai": {"base_url": "https://openai.test/v1", "api_key_env": "OPENAI_API_KEY"},
    "google": {"base_url": "https://google.test/v1", "api_key_env": "GEMINI_API_KEY"},
}
CATALOG = [
    {"name": "flash", "provider": "google", "api_id": "g", "clearance": "internal",
     "price_out_per_mtok": 1.0, "anchor": {"model": "a"}},
    {"name": "gpt", "provider": "openai", "api_id": "o", "clearance": "internal",
     "price_out_per_mtok": 10.0, "anchor": {"model": "b"}},
]  # fmt: skip


def make(calls, **kw):
    def upstream(request):
        calls.append((request.url.host, request.headers.get("authorization")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    base = ModelMeanPredictor().fit(np.zeros((2, 2)), np.ones((2, 2)), ["a", "b"])
    eco = EcoRoute(base, "fake", CATALOG)
    eco.embed = lambda texts: np.zeros((len(texts), 2), np.float32)
    backend = OpenAICompatibleBackend(
        PROVIDERS, env={"GEMINI_API_KEY": "server-g"}, caller_keys_only=True,
        transport=httpx.MockTransport(upstream),
    )  # fmt: skip
    return TestClient(create_app(eco, backend, providers=PROVIDERS, caller_keys=True, **kw))


def chat(client, headers):
    body = {"model": "ecoroute/auto", "messages": [{"role": "user", "content": "hi"}]}
    return client.post("/v1/chat/completions", json=body, headers=headers)


def test_only_providers_the_caller_has_keys_for_and_their_key_is_used():
    calls = []
    r = chat(make(calls), {"x-provider-key-openai": "sk-caller"})
    assert r.status_code == 200 and r.headers["x-ecoroute-model"] == "gpt"
    assert calls == [("openai.test", "Bearer sk-caller")]  # never the server's google key


def test_access_keys():
    calls = []
    client = make(calls, access_keys=["team-key"])
    assert client.get("/health").status_code == 200
    assert chat(client, {"x-provider-key-google": "g1"}).status_code == 401
    ok = {"x-provider-key-google": "g1", "x-ecoroute-key": "team-key"}
    assert chat(client, ok).status_code == 200
    bearer = {"x-provider-key-google": "g1", "authorization": "Bearer team-key"}
    assert chat(client, bearer).status_code == 200
    assert calls[-1] == ("google.test", "Bearer g1")


# Claude.ai subscription credentials (OAuth) on the Anthropic Messages endpoints.
OAUTH = "sk-ant-oat01-" + "Zx9TESTtokenNOTreal" * 3
ANTHROPIC = {
    "anthropic": {
        "anthropic_base_url": "https://anthropic.test",
        "api_key_env": "ANTHROPIC_API_KEY",
    }
}
CLAUDE = [
    {
        "name": "claude-haiku",
        "provider": "anthropic",
        "api_id": "claude-haiku-4-5",
        "clearance": "internal",
        "price_out_per_mtok": 5.0,
        "anchor": {"model": "a"},
    }
]
BODY = {"model": "claude-haiku-4-5", "max_tokens": 10,
        "messages": [{"role": "user", "content": "hi"}]}  # fmt: skip
OAUTH_HEADERS = [
    {"authorization": f"Bearer {OAUTH}"},
    {"authorization": f"Bearer {OAUTH}", "anthropic-beta": "oauth-2025-04-20"},
    {"x-api-key": OAUTH},
    {"x-api-key": "sk-ant-api03-fine", "anthropic-beta": "oauth-2025-04-20"},
]


def make_messages(calls, hosted, backend_hosted=None):
    """hosted: create_app(caller_keys=...); backend_hosted (default: the same): the
    AnthropicBackend's caller_keys_only."""
    backend_hosted = hosted if backend_hosted is None else backend_hosted

    def upstream(request):
        calls.append(dict(request.headers))
        if request.url.path.endswith("count_tokens"):
            return httpx.Response(200, json={"input_tokens": 3})
        return httpx.Response(200, json={"type": "message", "content": []})

    base = ModelMeanPredictor().fit(np.zeros((2, 1)), np.ones((2, 1)), ["a"])
    eco = EcoRoute(base, "fake", CLAUDE)
    eco.embed = lambda texts: np.zeros((len(texts), 2), np.float32)
    backend = AnthropicBackend(
        ANTHROPIC, env={"ANTHROPIC_API_KEY": "server-key"}, caller_keys_only=backend_hosted,
        transport=httpx.MockTransport(upstream),
    )  # fmt: skip
    app = create_app(eco, EchoBackend(), messages_backend=backend, providers=ANTHROPIC,
                     caller_keys=hosted)  # fmt: skip
    client = TestClient(app)
    client.backend = backend
    return client


@pytest.mark.parametrize("headers", OAUTH_HEADERS)
@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_hosted_refuses_oauth_token_and_sends_nothing(headers, path, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    calls = []
    r = make_messages(calls, hosted=True).post(path, json=BODY, headers=headers)
    assert r.status_code == 401
    assert r.json()["error"]["type"] == "authentication_error"
    assert "API key" in r.json()["error"]["message"]
    assert calls == []  # nothing forwarded upstream
    out = capsys.readouterr()
    for text in (r.text, str(dict(r.headers)), caplog.text, out.out, out.err):
        assert OAUTH not in text and "Zx9TEST" not in text
    assert "refused" in caplog.text  # the refusal is logged, the token is not


def test_hosted_oauth_token_in_any_header_is_refused():
    calls = []
    r = make_messages(calls, hosted=True).post(
        "/v1/messages", json=BODY, headers={"x-other": OAUTH, "x-api-key": "sk-ant-api03-x"}
    )
    assert r.status_code == 401 and calls == []


def test_oauth_detection():
    assert oauth_credential({"authorization": "Bearer anything"})
    assert oauth_credential({"x-api-key": OAUTH.upper()})
    assert oauth_credential({"anthropic-beta": "x-1, oauth-2025-04-20"})
    assert not oauth_credential({"x-api-key": "sk-ant-api03-abc", "anthropic-beta": "x-1"})
    assert not oauth_credential({})


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_hosted_api_key_still_works(path):
    calls = []
    r = make_messages(calls, hosted=True).post(
        path, json=BODY, headers={"x-api-key": "sk-ant-api03-caller", "anthropic-beta": "x-1"}
    )
    assert r.status_code == 200
    assert len(calls) == 1 and calls[0]["x-api-key"] == "sk-ant-api03-caller"
    assert "authorization" not in calls[0]


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_local_mode_still_forwards_the_users_own_oauth_login(path):
    calls = []
    headers = {"authorization": f"Bearer {OAUTH}", "anthropic-beta": "oauth-2025-04-20"}
    r = make_messages(calls, hosted=False).post(path, json=BODY, headers=headers)
    assert r.status_code == 200
    assert calls[0]["authorization"] == f"Bearer {OAUTH}"
    assert calls[0]["anthropic-beta"] == "oauth-2025-04-20"
    assert "x-api-key" not in calls[0]  # the server key is not added on top of a login


def _no_secret(r, caplog, capsys, secret="Zx9TEST"):
    out = capsys.readouterr()
    for text in (r.text, str(dict(r.headers)), caplog.text, out.out, out.err):
        assert secret not in text


# The OpenAI-format endpoint of a hosted gateway: the same refusal, before routing.
@pytest.mark.parametrize(
    "headers",
    [
        {"x-provider-key-anthropic": OAUTH},
        {"x-provider-key-openai": "sk-fine", "x-provider-key-anthropic": OAUTH},
        {"x-provider-key-openai": "sk-fine", "authorization": f"Bearer {OAUTH}"},
        {"x-provider-key-openai": "sk-fine", "anthropic-beta": "oauth-2025-04-20"},
    ],
)
def test_hosted_chat_refuses_oauth_token_and_sends_nothing(headers, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    calls = []
    r = chat(make(calls), headers)
    assert r.status_code == 401
    assert r.json()["error"]["type"] == "authentication_error"
    assert "API key" in r.json()["error"]["message"]
    assert calls == []
    assert "x-ecoroute-model" not in r.headers  # refused before routing
    _no_secret(r, caplog, capsys)


@pytest.mark.parametrize("headers", [{}, {"x-provider-key-openai": "  "}])
def test_hosted_chat_without_a_caller_key_is_refused_locally(headers, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    calls = []
    r = chat(make(calls), headers)
    assert r.status_code == 401 and calls == []
    assert r.json()["error"]["type"] == "authentication_error"
    assert "x-ecoroute-model" not in r.headers
    _no_secret(r, caplog, capsys, secret="server-g")


def test_hosted_chat_with_access_key_bearer_and_caller_key_still_works():
    calls = []
    client = make(calls, access_keys=["team-key"])
    r = chat(client, {"x-provider-key-openai": "sk-caller", "authorization": "Bearer team-key"})
    assert r.status_code == 200 and calls == [("openai.test", "Bearer sk-caller")]


def test_app_hosted_flag_alone_makes_the_openai_backend_hosted():
    base = ModelMeanPredictor().fit(np.zeros((2, 2)), np.ones((2, 2)), ["a", "b"])
    eco = EcoRoute(base, "fake", CATALOG)
    backend = OpenAICompatibleBackend(PROVIDERS, env={"GEMINI_API_KEY": "server-g"})
    create_app(eco, backend, providers=PROVIDERS, caller_keys=True)
    assert backend.caller_keys_only
    _, headers, _ = backend._request(CATALOG[0], {}, keys={})
    assert "authorization" not in headers  # never the server's key


# Hosted mode from either flag alone: create_app(caller_keys=True) or the backend's own
# caller_keys_only. Both must refuse OAuth, never use the server key, never forward
# Authorization, and refuse a request with no key before classifying it.
EITHER_FLAG = pytest.mark.parametrize(
    "app_flag, backend_flag", [(True, False), (False, True)], ids=["app-only", "backend-only"]
)


@EITHER_FLAG
@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
@pytest.mark.parametrize("headers", OAUTH_HEADERS)
def test_either_flag_refuses_oauth(app_flag, backend_flag, path, headers, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    calls = []
    client = make_messages(calls, app_flag, backend_flag)
    r = client.post(path, json=BODY, headers=headers)
    assert r.status_code == 401 and calls == []
    _no_secret(r, caplog, capsys)


@EITHER_FLAG
@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_either_flag_never_uses_the_server_key(app_flag, backend_flag, path, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    calls = []
    client = make_messages(calls, app_flag, backend_flag)
    for headers in ({}, {"x-api-key": ""}, {"anthropic-version": "2023-06-01"}):
        r = client.post(path, json=BODY, headers=headers)
        assert r.status_code == 401 and calls == []
        assert r.json()["error"]["type"] == "authentication_error"
        assert "x-ecoroute-model" not in r.headers  # refused before routing
        _no_secret(r, caplog, capsys, secret="server-key")
    # And the backend itself, whatever reaches it, adds no server key.
    assert "x-api-key" not in client.backend._headers(ANTHROPIC["anthropic"], {})


@EITHER_FLAG
@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_either_flag_never_forwards_authorization(app_flag, backend_flag, path):
    calls = []
    client = make_messages(calls, app_flag, backend_flag)
    r = client.post(path, json=BODY, headers={"x-api-key": "sk-ant-api03-caller"})
    assert r.status_code == 200 and len(calls) == 1
    assert calls[0]["x-api-key"] == "sk-ant-api03-caller" and "authorization" not in calls[0]
    assert client.backend.caller_keys_only
    sent = client.backend._headers(
        ANTHROPIC["anthropic"], {"authorization": "Bearer x", "x-api-key": "sk-ant-api03-c"}
    )
    assert "authorization" not in sent and sent["x-api-key"] == "sk-ant-api03-c"


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_local_mode_without_a_key_still_uses_the_server_key(path):
    calls = []
    r = make_messages(calls, hosted=False).post(path, json=BODY)
    assert r.status_code == 200 and calls[0]["x-api-key"] == "server-key"
