"""Strict fake providers (ecoroute.m2.fakes): every rejection rule with its status and error shape,
a minimal valid body per model, the documented success shapes and the scripted outcomes.

Fake providers only (httpx MockTransport); sockets are blocked and counted. No paid API, no key.
"""

from __future__ import annotations

import socket
from pathlib import Path

import httpx
import pytest

from ecoroute.m2 import fakes, schema
from ecoroute.m2.clients import AnthropicClient, ClientError, OpenRouterClient
from ecoroute.m2.fakes import (
    AUTO_MODEL,
    CLAUDE_MODELS,
    CLAUDE_SLUGS,
    FAKE_ANTHROPIC_KEY,
    FAKE_OPENROUTER_KEY,
    JUDGE_MODEL,
    FakeAnthropic,
    FakeOpenRouter,
)
from ecoroute.m2.grading import BlindItem, JudgeSettings, judge_request_body

A_URL = "https://api.anthropic.com/v1/messages"
O_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = tuple(CLAUDE_MODELS)
HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"
O_HAIKU, O_SONNET, O_OPUS = CLAUDE_SLUGS
SYSTEM = "Answer with one Python code block."
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    calls = []

    def refuse(*a, **k):
        calls.append(1)
        raise OSError("network blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield calls
    assert calls == [], "a test tried to open a network connection"


# --------------------------------------------------------------------------- helpers


def a_body(model=HAIKU, **extra):
    b = {"model": model, "max_tokens": 16000, "messages": [{"role": "user", "content": "Hi"}]}
    b.update(extra)
    return b


def a_post(fake, body, *, key=FAKE_ANTHROPIC_KEY, version=fakes.ANTHROPIC_VERSION, headers=None):
    h = {}
    if key is not None:
        h["x-api-key"] = key
    if version is not None:
        h["anthropic-version"] = version
    h.update(headers or {})
    with httpx.Client(transport=fake.transport()) as c:
        return c.post(A_URL, json=body, headers=h)


def a_error(r, status, etype, message=None):
    """Anthropic's documented error shape (api/errors, "Error shapes")."""
    assert r.status_code == status
    j = r.json()
    assert set(j) == {"type", "error", "request_id"}
    assert j["type"] == "error"
    assert set(j["error"]) == {"type", "message"}
    assert j["error"]["type"] == etype
    assert isinstance(j["error"]["message"], str) and j["error"]["message"]
    assert j["request_id"] == r.headers["request-id"]
    if message is not None:
        assert j["error"]["message"] == message
    return j


def o_body(model=O_HAIKU, **extra):
    b = {"model": model, "max_tokens": 16000, "messages": [{"role": "user", "content": "Hi"}]}
    b.update(extra)
    return b


def auto_body(allowed=CLAUDE_SLUGS, system=None):
    return OpenRouterClient.auto_body(list(allowed), "Hi", 21333 if system else 16000, system)


def judge_body():
    return {"model": JUDGE_MODEL, "temperature": 0, "reasoning": {"effort": "low"},
            "max_tokens": 2000, "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "Grade this."}]}  # fmt: skip


def o_post(fake, body, *, key=FAKE_OPENROUTER_KEY):
    h = {} if key is None else {"Authorization": f"Bearer {key}"}
    with httpx.Client(transport=fake.transport()) as c:
        return c.post(O_URL, json=body, headers=h)


def o_error(r, status, etype, message=None):
    """OpenRouter's documented error shape (errors-and-debugging)."""
    assert r.status_code == status
    j = r.json()
    assert set(j) == {"error"}
    assert set(j["error"]) == {"code", "message", "metadata"}
    assert j["error"]["code"] == status
    assert j["error"]["metadata"] == {"error_type": etype}
    assert isinstance(j["error"]["message"], str) and j["error"]["message"]
    if message is not None:
        assert j["error"]["message"] == message
    return j


# --------------------------------------------------------------------------- Anthropic: valid


@pytest.mark.parametrize("model", MODELS)
def test_anthropic_minimal_chat_body_passes(model):
    fake = FakeAnthropic()
    r = a_post(fake, AnthropicClient.body(model, "Hi", 16000))
    assert r.status_code == 200
    j = r.json()
    assert j["type"] == "message" and j["role"] == "assistant" and j["model"] == model
    # Thinking block first, empty under the default display, with a signature; then text.
    assert j["content"][0] == {"type": "thinking", "thinking": "", "signature": "fake-signature"}
    assert [b["type"] for b in j["content"]] == ["thinking", "text"]
    assert j["stop_reason"] == "end_turn" and j["stop_details"] is None
    u = j["usage"]
    assert u["service_tier"] == "standard" and u["inference_geo"] == "global"
    t = u["output_tokens_details"]["thinking_tokens"]
    assert 0 < t < u["output_tokens"]  # output_tokens includes thinking
    assert u["input_tokens"] > 0
    assert r.headers["request-id"].startswith("req_")


@pytest.mark.parametrize("model", MODELS)
def test_anthropic_minimal_code_body_passes_through_the_client(model):
    fake = FakeAnthropic()
    client = AnthropicClient(FAKE_ANTHROPIC_KEY, timeout_s=5, transport=fake.transport(),
                             max_output_tokens={m: 128000 for m in MODELS})  # fmt: skip
    reply = client.send(AnthropicClient.body(model, "Write add.", 21333, SYSTEM))
    assert reply.http_status == 200 and reply.stop == "end_turn"
    assert "def add" in reply.text  # text blocks only, the thinking block is not kept
    assert reply.served_model == model
    assert fake.calls == [{"path": "/v1/messages", "model": model, "status": 200}]


def test_anthropic_bearer_api_key_and_documented_optional_fields_pass():
    # api/overview: Authorization: Bearer takes a Developer API key too.
    fake = FakeAnthropic()
    body = a_body(SONNET, thinking={"type": "adaptive", "display": "summarized"},
                  output_config={"effort": "low"}, service_tier="auto", stop_sequences=["X"],
                  tool_choice={"type": "auto"}, metadata={"user_id": "u"})  # fmt: skip
    r = a_post(fake, body, key=None, headers={"Authorization": f"Bearer {FAKE_ANTHROPIC_KEY}"})
    assert r.status_code == 200
    assert r.json()["content"][0]["thinking"] == "Fake thinking summary."


@pytest.mark.parametrize("effort", fakes.EFFORTS)
@pytest.mark.parametrize("model", MODELS)
def test_anthropic_every_documented_effort_passes(model, effort):
    assert a_post(FakeAnthropic(), a_body(model, output_config={"effort": effort})).status_code == 200


def test_anthropic_max_tokens_bounds_that_pass():
    assert a_post(FakeAnthropic(), a_body(max_tokens=128000)).status_code == 200
    r = a_post(FakeAnthropic(), a_body(max_tokens=0))  # minimum 0 (cache pre-warm)
    assert r.status_code == 200 and r.json()["content"] == []


def test_anthropic_haiku_accepts_disabled_thinking_and_forced_tool_choice():
    r = a_post(FakeAnthropic(), a_body(HAIKU, thinking={"type": "disabled"},
                                       output_config={"effort": "high"}))  # fmt: skip
    assert r.status_code == 200
    j = r.json()
    assert [b["type"] for b in j["content"]] == ["text"]
    assert j["usage"]["output_tokens_details"]["thinking_tokens"] == 0
    assert a_post(FakeAnthropic(), a_body(HAIKU, tool_choice={"type": "any"})).status_code == 200


def test_anthropic_consecutive_user_turns_are_combined_not_rejected():
    msgs = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    assert a_post(FakeAnthropic(), a_body(messages=msgs)).status_code == 200


# --------------------------------------------------------------------------- Anthropic: rejects


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("field,value", [("temperature", 1), ("top_p", 0.99), ("top_k", 5),
                                         ("temperature", 0)])  # fmt: skip
def test_anthropic_rejects_sampling_fields_even_at_defaults(model, field, value):
    a_error(a_post(FakeAnthropic(), a_body(model, **{field: value})), 400, "invalid_request_error")


@pytest.mark.parametrize("model", MODELS)
def test_anthropic_rejects_thinking_enabled(model):
    body = a_body(model, thinking={"type": "enabled", "budget_tokens": 2048})
    a_error(a_post(FakeAnthropic(), body), 400, "invalid_request_error", fakes.MSG_THINKING_ENABLED)


@pytest.mark.parametrize("model", MODELS)
def test_anthropic_rejects_between_tools(model):
    body = a_body(model, thinking={"type": "between_tools"})
    a_error(a_post(FakeAnthropic(), body), 400, "invalid_request_error", fakes.MSG_BETWEEN_TOOLS)


@pytest.mark.parametrize("model", [SONNET, OPUS])
def test_anthropic_rejects_disabled_thinking_on_always_on_models(model):
    body = a_body(model, thinking={"type": "disabled"})
    a_error(a_post(FakeAnthropic(), body), 400, "invalid_request_error",
            fakes.MSG_THINKING_DISABLED)  # fmt: skip


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_anthropic_rejects_haiku_disabled_thinking_above_high(effort):
    body = a_body(HAIKU, thinking={"type": "disabled"}, output_config={"effort": effort})
    j = a_error(a_post(FakeAnthropic(), body), 400, "invalid_request_error")
    assert j["error"]["message"].startswith(f"output_config.effort '{effort}' is not supported")


def test_anthropic_rejects_display_with_disabled_thinking():
    body = a_body(HAIKU, thinking={"type": "disabled", "display": "omitted"})
    a_error(a_post(FakeAnthropic(), body), 400, "invalid_request_error")


@pytest.mark.parametrize("thinking", [{"type": "sometimes"}, "adaptive",
                                      {"type": "adaptive", "display": "verbose"},
                                      {"type": "adaptive", "display": "titles"},
                                      {"type": "adaptive", "budget_tokens": 10}])  # fmt: skip
def test_anthropic_rejects_malformed_thinking(thinking):
    a_error(a_post(FakeAnthropic(), a_body(SONNET, thinking=thinking)), 400,
            "invalid_request_error")  # fmt: skip


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("effort", ["minimal", "none", "ultra", 3])
def test_anthropic_rejects_effort_outside_the_five_levels(model, effort):
    body = a_body(model, output_config={"effort": effort})
    a_error(a_post(FakeAnthropic(), body), 400, "invalid_request_error")


@pytest.mark.parametrize("model", MODELS)
def test_anthropic_rejects_prefill(model):
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Sure,"}]
    a_error(a_post(FakeAnthropic(), a_body(model, messages=msgs)), 400, "invalid_request_error",
            fakes.MSG_PREFILL)  # fmt: skip


@pytest.mark.parametrize("messages", [
    [], "Hi", [{"role": "user"}], [{"content": "Hi"}], [{"role": "system", "content": "Hi"}],
    [{"role": "user", "content": ""}], [{"role": "user", "content": 3}],
    [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}], ["Hi"],
])  # fmt: skip
def test_anthropic_rejects_empty_or_role_broken_messages(messages):
    a_error(a_post(FakeAnthropic(), a_body(messages=messages)), 400, "invalid_request_error")


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("max_tokens", [-1, 128001, 1_000_000, 16000.0, "16000", True, None])
def test_anthropic_rejects_max_tokens_out_of_bounds(model, max_tokens):
    a_error(a_post(FakeAnthropic(), a_body(model, max_tokens=max_tokens)), 400,
            "invalid_request_error")  # fmt: skip


@pytest.mark.parametrize("missing", ["model", "max_tokens", "messages"])
def test_anthropic_rejects_a_missing_required_field(missing):
    body = a_body()
    del body[missing]
    a_error(a_post(FakeAnthropic(), body), 400, "invalid_request_error")


@pytest.mark.parametrize("model", [SONNET, OPUS])
@pytest.mark.parametrize("choice", [{"type": "any"}, {"type": "tool", "name": "f"}])
def test_anthropic_rejects_forced_tool_choice(model, choice):
    a_error(a_post(FakeAnthropic(), a_body(model, tool_choice=choice)), 400,
            "invalid_request_error", fakes.MSG_FORCED_TOOL)  # fmt: skip


@pytest.mark.parametrize("field", ["foo", "reasoning", "plugins", "n", "presence_penalty"])
def test_anthropic_rejects_unknown_top_level_fields(field):
    j = a_error(a_post(FakeAnthropic(), a_body(**{field: 1})), 400, "invalid_request_error")
    assert j["error"]["message"] == f"{field}: Extra inputs are not permitted"


@pytest.mark.parametrize("system", [3, [{"type": "image"}], {"text": "x"}])
def test_anthropic_rejects_a_malformed_system_prompt(system):
    a_error(a_post(FakeAnthropic(), a_body(system=system)), 400, "invalid_request_error")


def test_anthropic_rejects_an_unknown_service_tier():
    a_error(a_post(FakeAnthropic(), a_body(service_tier="priority")), 400,
            "invalid_request_error")  # fmt: skip


@pytest.mark.parametrize("model", ["claude-haiku-5-5-20261001", "claude-haiku-5.5",
                                   "anthropic/claude-haiku-5.5", "claude-sonnet-5", "", 7])  # fmt: skip
def test_anthropic_rejects_an_unknown_model_with_404(model):
    a_error(a_post(FakeAnthropic(), a_body(model=model)), 404, "not_found_error")


@pytest.mark.parametrize("key", [None, "sk-ant-api03-wrong", "", "sk-ant-oat01-subscription"])
def test_anthropic_rejects_a_bad_or_missing_key_with_401(key):
    a_error(a_post(FakeAnthropic(), a_body(), key=key), 401, "authentication_error")


def test_anthropic_rejects_a_missing_version_header_with_400():
    # ASSUMPTION in the fake (docs silent on the status): 400 invalid_request_error.
    a_error(a_post(FakeAnthropic(), a_body(), version=None), 400, "invalid_request_error")


def test_anthropic_fake_supports_only_api_version_2026_10_21():
    a_error(a_post(FakeAnthropic(), a_body(), version="2023-06-01"), 400,
            "invalid_request_error")  # fmt: skip


def test_anthropic_opus_without_data_retention_is_a_400():
    fake = FakeAnthropic(data_retention=False)
    a_error(a_post(fake, a_body(OPUS)), 400, "invalid_request_error", fakes.MSG_DATA_RETENTION)
    assert fakes.MSG_DATA_RETENTION == ("In order to access this model, your organization or "
                                        "workspace must have data retention enabled.")  # fmt: skip
    assert a_post(fake, a_body(SONNET)).status_code == 200


def test_anthropic_wrong_path_is_404():
    with httpx.Client(transport=FakeAnthropic().transport()) as c:
        r = c.post("https://api.anthropic.com/v1/complete", json=a_body(),
                   headers={"x-api-key": FAKE_ANTHROPIC_KEY, "anthropic-version": "2026-10-21"})
    a_error(r, 404, "not_found_error")


def test_anthropic_rejects_a_body_that_is_not_a_json_object():
    with httpx.Client(transport=FakeAnthropic().transport()) as c:
        r = c.post(A_URL, content=b"not json",
                   headers={"x-api-key": FAKE_ANTHROPIC_KEY, "anthropic-version": "2026-10-21"})
    a_error(r, 400, "invalid_request_error")


def test_anthropic_stream_is_not_modelled():
    with pytest.raises(fakes.FakeUnsupported):
        a_post(FakeAnthropic(), a_body(stream=True))


# --------------------------------------------------------------------------- Anthropic: scripts


def test_anthropic_refusal_before_any_output():
    fake = FakeAnthropic()
    fake.push(fakes.refusal(category="cyber"))
    j = a_post(fake, a_body()).json()
    assert j["stop_reason"] == "refusal" and j["content"] == []
    assert j["stop_details"] == {"type": "refusal", "category": "cyber", "explanation": None}
    assert j["usage"]["input_tokens"] > 0  # usage reports tokens on a refusal


def test_anthropic_refusal_partway_through_keeps_the_partial_blocks():
    fake = FakeAnthropic()
    fake.push(fakes.refusal(after_output=True, category=None))
    j = a_post(fake, a_body(SONNET)).json()
    assert j["stop_reason"] == "refusal" and j["stop_details"]["category"] is None
    assert [b["type"] for b in j["content"]] == ["thinking", "text"]


def test_anthropic_max_tokens_stop_with_only_a_thinking_block():
    fake = FakeAnthropic()
    fake.push(fakes.stop_at_limit())
    j = a_post(fake, a_body(OPUS)).json()
    assert j["stop_reason"] == "max_tokens"
    assert [b["type"] for b in j["content"]] == ["thinking"]
    u = j["usage"]
    assert u["output_tokens"] == u["output_tokens_details"]["thinking_tokens"] == 16000


@pytest.mark.parametrize("status,etype", [(429, "rate_limit_error"), (500, "api_error"),
                                          (529, "overloaded_error"), (504, "timeout_error"),
                                          (409, "conflict_error")])  # fmt: skip
def test_anthropic_scripted_http_errors_have_the_documented_shape(status, etype):
    fake = FakeAnthropic()
    fake.push(fakes.http_error(status, retry_after=7, should_retry=False))
    r = a_post(fake, a_body())
    a_error(r, status, etype)
    assert r.headers["retry-after"] == "7" and r.headers["x-should-retry"] == "false"
    assert schema.classify_error("anthropic", status, None) == schema.RETRYABLE


def test_anthropic_scripted_error_without_retry_headers():
    fake = FakeAnthropic()
    fake.push(fakes.http_error(503))
    r = a_post(fake, a_body())
    a_error(r, 503, "api_error")
    assert "retry-after" not in r.headers and "x-should-retry" not in r.headers


def test_anthropic_timeout_and_connect_error_reach_the_client_as_such():
    fake = FakeAnthropic()
    fake.push(fakes.timeout(), fakes.connect_error())
    client = AnthropicClient(FAKE_ANTHROPIC_KEY, timeout_s=5, transport=fake.transport())
    body = AnthropicClient.body(HAIKU, "Hi", 16000)
    with pytest.raises(ClientError) as e:
        client.send(body)
    assert e.value.kind == "timeout" and e.value.retryable
    with pytest.raises(ClientError) as e:
        client.send(body)
    assert e.value.kind == "connect_error"
    assert client.send(body).http_status == 200  # the script is used up


def test_anthropic_unconfirmed_tier_and_geo_can_be_scripted():
    fake = FakeAnthropic()
    fake.push(fakes.ok(service_tier="priority", inference_geo="us"))
    u = a_post(fake, a_body()).json()["usage"]
    assert u["service_tier"] == "priority" and u["inference_geo"] == "us"


def test_anthropic_per_model_script_and_rejected_requests_do_not_consume_it():
    fake = FakeAnthropic()
    fake.push(fakes.http_error(429), model=OPUS)
    assert a_post(fake, a_body(OPUS, temperature=1)).status_code == 400
    assert a_post(fake, a_body(HAIKU)).status_code == 200
    assert fake.pending() == 1
    assert a_post(fake, a_body(OPUS)).status_code == 429
    assert fake.pending() == 0
    assert [c["status"] for c in fake.calls] == [400, 200, 429]


def test_anthropic_zero_usage_mode():
    fake = FakeAnthropic(zero_usage=True)
    u = a_post(fake, a_body()).json()["usage"]
    assert u["input_tokens"] == u["output_tokens"] == 0
    assert u["output_tokens_details"]["thinking_tokens"] == 0


def test_push_takes_outcomes_only_and_outcomes_fit_their_provider():
    with pytest.raises(TypeError):
        FakeAnthropic().push("429")
    fake = FakeAnthropic()
    fake.push(fakes.error_in_200(502))
    with pytest.raises(ValueError):
        a_post(fake, a_body())
    with pytest.raises(ValueError):
        fakes.error_in_200(502, where="nowhere")


def test_calls_log_holds_no_prompt_text():
    fake = FakeAnthropic()
    a_post(fake, a_body(messages=[{"role": "user", "content": "secret prompt"}]))
    assert "secret" not in repr(fake.calls)


# --------------------------------------------------------------------------- OpenRouter: valid


@pytest.mark.parametrize("slug", CLAUDE_SLUGS)
def test_openrouter_minimal_claude_slug_body_passes(slug):
    fake = FakeOpenRouter()
    r = o_post(fake, o_body(slug))
    assert r.status_code == 200
    j = r.json()
    assert j["model"] == slug and j["id"].startswith("gen-")
    c = j["choices"][0]
    assert c["finish_reason"] == "stop" and c["message"]["content"] == "Hello."
    u = j["usage"]
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
    assert 0 < u["completion_tokens_details"]["reasoning_tokens"] < u["completion_tokens"]
    cd = u["cost_details"]
    assert u["cost"] == pytest.approx(cd["upstream_inference_prompt_cost"]
                                      + cd["upstream_inference_completions_cost"])  # fmt: skip
    assert u["is_byok"] is False


@pytest.mark.parametrize("system", [None, SYSTEM])
def test_openrouter_minimal_auto_body_passes_through_the_client(system):
    fake = FakeOpenRouter()
    client = OpenRouterClient(FAKE_OPENROUTER_KEY, timeout_s=5, transport=fake.transport())
    reply = client.send(auto_body(system=system))
    assert reply.http_status == 200 and reply.stop == "stop"
    assert reply.served_model in CLAUDE_SLUGS  # the served model, inside allowed_models
    assert ("def add" in reply.text) == (system is not None)
    assert client.generation_cost(reply.generation_id) == pytest.approx(reply.usage["cost"])
    assert fake.ignored_fields == []


def test_openrouter_minimal_judge_body_passes():
    fake = FakeOpenRouter()
    body = judge_body()
    OpenRouterClient.check_judge(body, JUDGE_MODEL, 2000)
    r = o_post(fake, body)
    assert r.status_code == 200
    j = r.json()
    assert j["model"] == JUDGE_MODEL
    assert j["choices"][0]["message"]["content"] == fakes.FAKE_JUDGE_REPLY


def test_openrouter_judge_is_reasoning_mandatory_and_the_production_body_passes():
    # https://openrouter.ai/api/v1/models (re-read 2026-12-31): google/gemini-4-carbon has
    # reasoning.mandatory true.
    assert fakes.OPENROUTER_MODELS[JUDGE_MODEL].reasoning_mandatory
    settings = JudgeSettings.from_config(schema.load_config(ROOT / "configs" / "m2.yaml"))
    body = judge_request_body(settings, BlindItem("b1", "Hi", "Hello."))
    assert body["model"] == JUDGE_MODEL and body["reasoning"] == {"effort": "low"}
    fake = FakeOpenRouter()
    r = o_post(fake, body)
    assert r.status_code == 200 and fake.ignored_fields == []
    assert r.json()["choices"][0]["message"]["content"] == fakes.FAKE_JUDGE_REPLY
    body["reasoning"] = {"effort": "none"}
    o_error(o_post(fake, body), 400, "invalid_request", fakes.MSG_REASONING_MANDATORY)


def test_openrouter_auto_wildcard_restriction_and_auto_max_tokens_bound():
    fake = FakeOpenRouter()
    body = auto_body(allowed=["anthropic/*"])
    body["max_tokens"] = 65536
    r = o_post(fake, body)
    assert r.status_code == 200 and r.json()["model"] in CLAUDE_SLUGS


def test_openrouter_haiku_may_disable_reasoning_and_force_a_tool():
    fake = FakeOpenRouter()
    assert o_post(fake, o_body(O_HAIKU, reasoning={"enabled": False})).status_code == 200
    assert o_post(fake, o_body(O_HAIKU, tool_choice="required")).status_code == 200


def test_openrouter_documented_sampling_values_pass_on_claude_slugs():
    assert o_post(FakeOpenRouter(), o_body(O_HAIKU, temperature=1)).status_code == 200
    assert o_post(FakeOpenRouter(), o_body(O_SONNET, top_p=0.99)).status_code == 200


def test_openrouter_unknown_fields_are_ignored_and_recorded():
    # api_reference/overview: an unsupported request parameter "is ignored".
    fake = FakeOpenRouter()
    assert o_post(fake, o_body(O_SONNET, foo=1, seed=3)).status_code == 200
    assert fake.ignored_fields == ["foo", "seed"]


def test_openrouter_auto_beta_plugin_settings_are_ignored_so_the_pool_is_unrestricted():
    # auto-router: settings under the other slug's plugin id "are accepted but silently ignored".
    fake = FakeOpenRouter()
    body = auto_body()
    body["plugins"][0]["id"] = "auto-beta-router"
    r = o_post(fake, body)
    assert r.status_code == 200
    assert r.json()["model"] not in CLAUDE_SLUGS  # the restriction was lost
    assert fake.ignored_fields == ["plugins[auto-beta-router]"]


# --------------------------------------------------------------------------- OpenRouter: rejects


@pytest.mark.parametrize("model", CLAUDE_SLUGS + (AUTO_MODEL,))
@pytest.mark.parametrize("extra", [{"temperature": 0}, {"top_k": 5}, {"top_p": 1},
                                   {"temperature": 1, "top_p": 0.99}])  # fmt: skip
def test_openrouter_rejects_sampling_fields_on_claude_models(model, extra):
    body = auto_body() if model == AUTO_MODEL else o_body(model)
    body.update(extra)
    o_error(o_post(FakeOpenRouter(), body), 400, "invalid_request")


@pytest.mark.parametrize("slug", [O_SONNET, O_OPUS, JUDGE_MODEL])
@pytest.mark.parametrize("reasoning", [{"enabled": False}, {"effort": "none"},
                                       {"enabled": False, "effort": "low"}])  # fmt: skip
def test_openrouter_rejects_disabled_reasoning_on_mandatory_models(slug, reasoning):
    o_error(o_post(FakeOpenRouter(), o_body(slug, reasoning=reasoning)), 400, "invalid_request",
            fakes.MSG_REASONING_MANDATORY)  # fmt: skip


@pytest.mark.parametrize("reasoning", [{"effort": "ultra"}, "low"])
def test_openrouter_rejects_a_malformed_reasoning_field(reasoning):
    o_error(o_post(FakeOpenRouter(), o_body(reasoning=reasoning)), 400, "invalid_request")


@pytest.mark.parametrize("model", CLAUDE_SLUGS + (AUTO_MODEL,))
def test_openrouter_rejects_prefill(model):
    body = auto_body() if model == AUTO_MODEL else o_body(model)
    body["messages"].append({"role": "assistant", "content": "Sure,"})
    o_error(o_post(FakeOpenRouter(), body), 400, "invalid_request", fakes.MSG_PREFILL)


@pytest.mark.parametrize("messages", [[], None, "Hi", [{"role": "robot", "content": "Hi"}],
                                      [{"role": "user", "content": ""}], [{"role": "user"}],
                                      ["Hi"]])  # fmt: skip
def test_openrouter_rejects_empty_or_role_broken_messages(messages):
    o_error(o_post(FakeOpenRouter(), o_body(messages=messages)), 400, "invalid_prompt")


@pytest.mark.parametrize("model,max_tokens", [(O_HAIKU, 0), (O_SONNET, -5), (O_OPUS, 128001),
                                              (O_HAIKU, 16000.5), (AUTO_MODEL, 65537),
                                              (AUTO_MODEL, 0), (JUDGE_MODEL, 0)])  # fmt: skip
def test_openrouter_rejects_max_tokens_out_of_bounds(model, max_tokens):
    body = auto_body() if model == AUTO_MODEL else o_body(model)
    body["max_tokens"] = max_tokens
    o_error(o_post(FakeOpenRouter(), body), 400, "invalid_request")


@pytest.mark.parametrize("slug", [O_SONNET, O_OPUS])
@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "f"}}])
def test_openrouter_rejects_forced_tool_choice(slug, choice):
    o_error(o_post(FakeOpenRouter(), o_body(slug, tool_choice=choice)), 400, "invalid_request",
            fakes.MSG_FORCED_TOOL)  # fmt: skip


@pytest.mark.parametrize("model", ["anthropic/claude-haiku-5-5", "claude-haiku-5-5",
                                   "anthropic/claude-sonnet-5.6:online", "openrouter/auto-x", 3])  # fmt: skip
def test_openrouter_rejects_an_unknown_model_with_404(model):
    o_error(o_post(FakeOpenRouter(), o_body(model)), 404, "not_found")


@pytest.mark.parametrize("key", [None, "sk-or-v1-wrong", ""])
def test_openrouter_rejects_a_bad_or_missing_key_with_401(key):
    o_error(o_post(FakeOpenRouter(), o_body(), key=key), 401, "authentication")


@pytest.mark.parametrize("allowed", [["nobody/*"], [], ["anthropic/claude-haiku-4.5"]])
def test_openrouter_auto_with_no_eligible_model_is_404(allowed):
    body = {**auto_body(), "plugins": [{"id": "auto-router", "allowed_models": allowed}]}
    j = o_error(o_post(FakeOpenRouter(), body), 404, "not_found")
    assert "allowed_models" in j["error"]["message"]


@pytest.mark.parametrize("plugins", ["auto-router", [{"allowed_models": ["anthropic/*"]}],
                                     [{"id": "auto-router", "allowed_models": "anthropic/*"}],
                                     [{"id": "auto-router", "allowed_models": [3]}]])  # fmt: skip
def test_openrouter_rejects_a_malformed_auto_plugin(plugins):
    o_error(o_post(FakeOpenRouter(), {**auto_body(), "plugins": plugins}), 400, "invalid_request")


def test_openrouter_wrong_path_is_404_and_body_must_be_json():
    with httpx.Client(transport=FakeOpenRouter().transport()) as c:
        h = {"Authorization": f"Bearer {FAKE_OPENROUTER_KEY}"}
        o_error(c.post("https://openrouter.ai/api/v1/completions", json=o_body(), headers=h),
                404, "not_found")  # fmt: skip
        o_error(c.post(O_URL, content=b"[1]", headers=h), 400, "invalid_request")


# --------------------------------------------------------------------------- OpenRouter: scripts


def test_openrouter_refusal_is_content_filter_with_message_refusal():
    # errors-and-debugging "Content policy": "Chat Completions returns `message.refusal` with
    # `finish_reason: "content_filter"`".
    fake = FakeOpenRouter()
    fake.push(fakes.refusal())
    j = o_post(fake, o_body()).json()
    c = j["choices"][0]
    assert c["finish_reason"] == "content_filter" and c["message"]["content"] == ""
    assert isinstance(c["message"]["refusal"], str) and c["message"]["refusal"]
    assert j["usage"]["prompt_tokens"] > 0


@pytest.mark.parametrize("model", [O_SONNET, AUTO_MODEL])
def test_openrouter_refusal_after_output_keeps_the_partial_text_and_the_refusal(model):
    fake = FakeOpenRouter()
    fake.push(fakes.refusal(after_output=True))
    j = o_post(fake, auto_body() if model == AUTO_MODEL else o_body(model)).json()
    c = j["choices"][0]
    assert c["finish_reason"] == "content_filter"
    assert c["message"]["content"] == "Partial answer"
    assert c["message"]["refusal"] == fakes.FAKE_REFUSAL_TEXT
    u = j["usage"]
    assert u["completion_tokens"] > u["completion_tokens_details"]["reasoning_tokens"]


@pytest.mark.parametrize("outcome", [None, "stop_at_limit"])
def test_openrouter_a_reply_that_is_not_a_refusal_has_refusal_null(outcome):
    # api_reference/overview response example: "refusal": null.
    fake = FakeOpenRouter()
    if outcome:
        fake.push(fakes.stop_at_limit())
    for body in (o_body(), auto_body(), judge_body()):
        m = o_post(fake, body).json()["choices"][0]["message"]
        assert "refusal" in m and m["refusal"] is None


def test_openrouter_stop_at_limit_with_only_reasoning():
    fake = FakeOpenRouter()
    fake.push(fakes.stop_at_limit())
    j = o_post(fake, auto_body()).json()
    assert j["choices"][0]["finish_reason"] == "length"
    assert j["choices"][0]["message"]["content"] == ""
    u = j["usage"]
    assert u["completion_tokens"] == u["completion_tokens_details"]["reasoning_tokens"] == 16000


@pytest.mark.parametrize("status,etype", [(429, "rate_limit_exceeded"),
                                          (503, "provider_overloaded"),
                                          (502, "provider_unavailable"), (408, "timeout")])  # fmt: skip
def test_openrouter_scripted_http_errors_have_the_documented_shape(status, etype):
    fake = FakeOpenRouter()
    fake.push(fakes.http_error(status, retry_after=3, should_retry=True))
    r = o_post(fake, o_body())
    o_error(r, status, etype)
    assert r.headers["retry-after"] == "3" and r.headers["x-should-retry"] == "true"
    assert schema.classify_error("openrouter", status, etype) == schema.RETRYABLE


@pytest.mark.parametrize("etype", ["content_policy_violation", "refusal"])
def test_openrouter_scripted_policy_error(etype):
    fake = FakeOpenRouter()
    fake.push(fakes.http_error(403, error_type=etype))
    o_error(o_post(fake, o_body()), 403, etype)
    assert schema.classify_error("openrouter", 403, etype) == schema.POLICY_REFUSAL


def test_openrouter_200_with_error_at_the_top_level():
    fake = FakeOpenRouter()
    fake.push(fakes.error_in_200(502))
    r = o_post(fake, o_body())
    assert r.status_code == 200
    j = r.json()
    assert "choices" not in j and "usage" not in j and j["id"].startswith("gen-")
    assert j["error"] == {"code": 502, "message": "fake provider error",
                          "metadata": {"error_type": "provider_unavailable"}}  # fmt: skip


def test_openrouter_200_with_error_on_the_choice_still_has_usage():
    # api_reference/overview: "Usage data is always returned for non-streaming."
    fake = FakeOpenRouter()
    fake.push(fakes.error_in_200(429, where="choice"))
    j = o_post(fake, o_body()).json()
    c = j["choices"][0]
    assert c["finish_reason"] == "error" and c["error"]["code"] == 429
    assert c["error"]["metadata"]["error_type"] == "rate_limit_exceeded"
    u = j["usage"]
    assert u["prompt_tokens"] > 0 and u["completion_tokens"] == 0
    client = OpenRouterClient(FAKE_OPENROUTER_KEY, timeout_s=5, transport=fake.transport())
    assert client.generation_cost(j["id"]) == pytest.approx(u["cost"])


def test_openrouter_errors_without_metadata_per_outcome():
    # errors-and-debugging ErrorResponse: `metadata?: Record<string, unknown>` (optional).
    fake = FakeOpenRouter()
    fake.push(fakes.http_error(429, metadata=False), fakes.error_in_200(502, metadata=False),
              fakes.error_in_200(429, where="choice", metadata=False))  # fmt: skip
    r = o_post(fake, o_body())
    assert r.status_code == 429 and r.json() == {"error": {"code": 429, "message": "fake error"}}
    j = o_post(fake, o_body()).json()
    assert j["error"] == {"code": 502, "message": "fake provider error"}
    c = o_post(fake, o_body()).json()["choices"][0]
    assert c["error"] == {"code": 429, "message": "fake provider error"}
    fake.push(fakes.http_error(503))  # the default keeps metadata
    o_error(o_post(fake, o_body()), 503, "provider_overloaded")


def test_openrouter_errors_without_metadata_for_the_whole_fake():
    fake = FakeOpenRouter(error_metadata=False)
    for r in (o_post(fake, o_body(), key="sk-or-v1-wrong"), o_post(fake, o_body("nobody/x")),
              o_post(fake, o_body(O_SONNET, reasoning={"effort": "none"}))):  # fmt: skip
        assert r.status_code in (400, 401, 404)
        assert set(r.json()) == {"error"}
        assert set(r.json()["error"]) == {"code", "message"}
        assert r.json()["error"]["code"] == r.status_code
    fake.push(fakes.http_error(429), fakes.error_in_200(502))
    assert "metadata" not in o_post(fake, o_body()).json()["error"]
    assert "metadata" not in o_post(fake, o_body()).json()["error"]
    with httpx.Client(transport=fake.transport()) as c:
        r = c.get("https://openrouter.ai/api/v1/generation", params={"id": "gen-x"},
                  headers={"Authorization": f"Bearer {FAKE_OPENROUTER_KEY}"})
    assert r.status_code == 404 and "metadata" not in r.json()["error"]


def test_openrouter_timeout_and_connect_error_reach_the_client_as_such():
    fake = FakeOpenRouter()
    fake.push(fakes.timeout(), fakes.connect_error())
    client = OpenRouterClient(FAKE_OPENROUTER_KEY, timeout_s=5, transport=fake.transport())
    with pytest.raises(ClientError) as e:
        client.send(auto_body())
    assert e.value.kind == "timeout"
    with pytest.raises(ClientError) as e:
        client.send(judge_body())
    assert e.value.kind == "connect_error"


def test_openrouter_served_model_can_be_scripted():
    fake = FakeOpenRouter()
    fake.push(fakes.ok(served_model="openai/gpt-6.3-astra"), model=AUTO_MODEL)
    assert o_post(fake, auto_body()).json()["model"] == "openai/gpt-6.3-astra"


def test_openrouter_zero_usage_mode():
    fake = FakeOpenRouter(zero_usage=True)
    j = o_post(fake, auto_body()).json()
    u = j["usage"]
    assert u["prompt_tokens"] == u["completion_tokens"] == u["total_tokens"] == 0
    assert u["completion_tokens_details"]["reasoning_tokens"] == 0
    assert u["cost"] == 0 and set(u["cost_details"].values()) <= {0, None}
    client = OpenRouterClient(FAKE_OPENROUTER_KEY, timeout_s=5, transport=fake.transport())
    assert client.generation_cost(j["id"]) == 0


def test_openrouter_generation_lookup_needs_the_key_and_a_known_id():
    fake = FakeOpenRouter()
    with httpx.Client(transport=fake.transport()) as c:
        r = c.get("https://openrouter.ai/api/v1/generation", params={"id": "gen-x"})
        o_error(r, 401, "authentication")
        r = c.get("https://openrouter.ai/api/v1/generation", params={"id": "gen-x"},
                  headers={"Authorization": f"Bearer {FAKE_OPENROUTER_KEY}"})
        o_error(r, 404, "not_found")
