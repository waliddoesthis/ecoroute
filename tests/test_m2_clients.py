"""Milestone 2 clients (task 20): the exact production bodies through the strict fakes, every
mutation refused by the client and (sent raw) answered as the fake documents it, response parsing
(refusals, stops, 200-with-error), error codes, retry headers, timeouts and rule 3.

Fake providers only (httpx MockTransport); sockets are blocked and counted. No paid API, no key.
"""

from __future__ import annotations

import logging
import socket
from pathlib import Path

import httpx
import pytest

from ecoroute.m2 import clients as m2_clients
from ecoroute.m2 import fakes
from ecoroute.m2.clients import (
    AnthropicClient,
    ClientError,
    OpenRouterClient,
    Reply,
    RequestRefused,
)
from ecoroute.m2.fakes import (
    CLAUDE_SLUGS,
    FAKE_ANTHROPIC_KEY,
    FAKE_JUDGE_REPLY,
    FAKE_OPENROUTER_KEY,
    FakeAnthropic,
    FakeOpenRouter,
)
from ecoroute.m2.grading import BlindItem, JudgeSettings, judge_request_body
from ecoroute.m2.schema import HARD_STOP, POLICY_REFUSAL, RETRYABLE, load_config

ROOT = Path(__file__).resolve().parents[1]
A_URL = "https://api.anthropic.com/v1/messages"
O_URL = "https://openrouter.ai/api/v1/chat/completions"
HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"
MODELS = (HAIKU, SONNET, OPUS)
ENDPOINTS = ("chat", "code")
MARKER_KEY = "sk-MARKERKEY-0123456789"
MARKER_PROMPT = "PROMPTMARKER-7f3a"
MARKER_ANSWER = "ANSWERMARKER-91bc"
MARKER_MESSAGE = "ERRORMESSAGEMARKER-55aa"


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


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "m2.yaml")


def limits(cfg):
    return {e["api_id"]: e["max_output_tokens"] for e in cfg["_catalog_entries"].values()}


def claude_body(cfg, model, ep, prompt="Write add(a, b)."):
    """The exact production body (as harness.answer_spec builds it), from the real config."""
    e = cfg["_catalog_entries"][model]
    system = cfg["calls"]["code_system_prompt"] if ep == "code" else None
    return AnthropicClient.body(e["api_id"], prompt, cfg["calls"]["max_tokens"][ep], system)


def auto_body(cfg, ep, prompt="Write add(a, b)."):
    system = cfg["calls"]["code_system_prompt"] if ep == "code" else None
    return OpenRouterClient.auto_body(list(CLAUDE_SLUGS), prompt, cfg["calls"]["max_tokens"][ep],
                                      system)  # fmt: skip


def judge_body(cfg, prompt="What is 2 + 2?", answer="4"):
    return judge_request_body(JudgeSettings.from_config(cfg), BlindItem("b1", prompt, answer))


def a_client(cfg, fake, key=FAKE_ANTHROPIC_KEY):
    return AnthropicClient(key, timeout_s=cfg["calls"]["timeout_s"], transport=fake.transport(),
                           max_output_tokens=limits(cfg))  # fmt: skip


def o_client(cfg, fake, key=FAKE_OPENROUTER_KEY):
    return OpenRouterClient(key, timeout_s=cfg["calls"]["timeout_s"],
                            judge_timeout_s=cfg["judge"]["timeout_s"], transport=fake.transport())


def a_raw(fake, body):
    """Sent raw: the production headers, no client check."""
    h = {"x-api-key": FAKE_ANTHROPIC_KEY, "anthropic-version": m2_clients.ANTHROPIC_VERSION}
    with httpx.Client(transport=fake.transport()) as c:
        return c.post(A_URL, json=body, headers=h)


def o_raw(fake, body):
    with httpx.Client(transport=fake.transport()) as c:
        return c.post(O_URL, json=body, headers={"Authorization": f"Bearer {FAKE_OPENROUTER_KEY}"})


def handler_client(kind, handler, **kw):
    t = httpx.MockTransport(handler)
    if kind == "anthropic":
        return AnthropicClient("k", timeout_s=600, transport=t, **kw)
    return OpenRouterClient("k", timeout_s=600, transport=t, **kw)


# ---------------------------------------------------------------- production bodies pass


@pytest.mark.parametrize("ep", ENDPOINTS)
@pytest.mark.parametrize("model", MODELS)
def test_production_claude_body_passes_the_strict_fake_through_the_client(cfg, model, ep):
    fake = FakeAnthropic()
    reply = a_client(cfg, fake).send(claude_body(cfg, model, ep))
    assert reply.http_status == 200 and reply.stop == "end_turn" and not reply.refused
    assert reply.served_model == model
    assert ("def add" in reply.text) == (ep == "code")
    assert reply.usage["output_tokens_details"]["thinking_tokens"] > 0  # thinking ran ...
    assert reply.output_blocks == 2  # ... its block came first and was not kept
    assert fake.calls == [{"path": "/v1/messages", "model": model, "status": 200}]


@pytest.mark.parametrize("ep", ENDPOINTS)
def test_production_auto_body_passes_the_strict_fake_through_the_client(cfg, ep):
    fake = FakeOpenRouter()
    reply = o_client(cfg, fake).send(auto_body(cfg, ep))
    assert reply.http_status == 200 and reply.stop == "stop" and not reply.refused
    assert reply.served_model in CLAUDE_SLUGS
    assert ("def add" in reply.text) == (ep == "code")
    assert reply.generation_id and fake.ignored_fields == []
    assert fake.calls[-1]["status"] == 200


def test_production_judge_body_passes_the_strict_fake_through_the_client(cfg):
    fake = FakeOpenRouter()
    body = judge_body(cfg)
    assert set(body) == set(m2_clients.JUDGE_FIELDS)  # the judge body is unchanged
    reply = o_client(cfg, fake).send(body)
    assert reply.http_status == 200 and reply.text == FAKE_JUDGE_REPLY
    assert reply.served_model == cfg["judge"]["model"] and fake.ignored_fields == []
    assert "reasoning" not in reply.text  # the reasoning summary is never the answer


# ---------------------------------------------------------------- mutations

TOOL = {"name": "f", "description": "d", "input_schema": {"type": "object"}}
PREFILL = "prefill"
MUTATIONS = {
    "temperature_0": {"temperature": 0},
    "temperature_1": {"temperature": 1},
    "top_p": {"top_p": 0.5},
    "top_k": {"top_k": 5},
    "thinking_disabled": {"thinking": {"type": "disabled"}},
    "thinking_enabled": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
    "thinking_between_tools": {"thinking": {"type": "between_tools"}},
    "effort_none": {"output_config": {"effort": "none"}},
    PREFILL: PREFILL,
    "max_tokens_128001": {"max_tokens": 128_001},
    "tools": {"tools": [TOOL], "tool_choice": {"type": "any"}},
    "unknown_field": {"frobnicate": True},
}
# What the strict fake (the documented API) does with each mutation sent raw, where it is not a
# 400: Haiku 5.5 accepts thinking disabled ("Off, at high or lower") and forced tool use (only
# Sonnet/Opus 5.6 reject it). There the client's own check is the only guard.
ANTHROPIC_ACCEPTS = {(HAIKU, "thinking_disabled"), (HAIKU, "tools")}


def mutate(body, name):
    if name == PREFILL:
        return {**body, "messages": [*body["messages"], {"role": "assistant", "content": "{"}]}
    return {**body, **MUTATIONS[name]}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
@pytest.mark.parametrize("ep", ENDPOINTS)
@pytest.mark.parametrize("model", MODELS)
def test_claude_mutation_refused_by_the_client_and_by_the_fake(cfg, model, ep, name):
    body = mutate(claude_body(cfg, model, ep), name)
    fake = FakeAnthropic()
    with pytest.raises(RequestRefused):
        a_client(cfg, fake).send(body)
    assert fake.calls == []  # never sent
    r = a_raw(fake, body)
    if (model, name) in ANTHROPIC_ACCEPTS:
        assert r.status_code == 200
        return
    assert r.status_code == 400  # api/errors: invalid_request_error, the documented shape
    j = r.json()
    assert j["type"] == "error" and j["error"]["type"] == "invalid_request_error"
    assert j["request_id"] == r.headers["request-id"]


AUTO_MUTATIONS = {
    "temperature_0": {"temperature": 0}, "temperature_1": {"temperature": 1},
    "top_p": {"top_p": 0.5}, "top_k": {"top_k": 5},
    "thinking_disabled": {"reasoning": {"enabled": False}},
    "thinking_enabled": {"reasoning": {"max_tokens": 1024}},
    "thinking_between_tools": {"thinking": {"type": "between_tools"}},
    "effort_none": {"reasoning": {"effort": "none"}}, PREFILL: PREFILL,
    "max_tokens_128001": {"max_tokens": 128_001}, "tools": {"tools": [{"type": "function"}]},
    "unknown_field": {"frobnicate": True},
}  # fmt: skip
# Sent raw to the fake Auto Router (OpenRouter documents these): sampling fields are forwarded to
# a Claude model (temperature 1 alone is accepted, fakes._check_sampling); Auto is not a
# mandatory-reasoning model; unknown fields are ignored (api_reference/overview); tools are a
# valid Chat Completions field. Each of these is refused by the client only.
AUTO_RAW_200 = {"temperature_1", "thinking_disabled", "thinking_enabled", "thinking_between_tools",
                "effort_none", "tools", "unknown_field"}  # fmt: skip


@pytest.mark.parametrize("name", sorted(AUTO_MUTATIONS))
@pytest.mark.parametrize("ep", ENDPOINTS)
def test_auto_mutation_refused_by_the_client_and_answered_as_the_fake_documents(cfg, ep, name):
    base = auto_body(cfg, ep)
    body = (mutate(base, PREFILL) if name == PREFILL else {**base, **AUTO_MUTATIONS[name]})
    fake = FakeOpenRouter()
    with pytest.raises(RequestRefused):
        o_client(cfg, fake).send(body)
    assert fake.calls == []
    r = o_raw(fake, body)
    if name in AUTO_RAW_200:
        assert r.status_code == 200
        return
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == 400 and err["metadata"]["error_type"] == "invalid_request"


JUDGE_MUTATIONS = {
    "temperature_1": {"temperature": 1}, "top_p": {"top_p": 0.5}, "top_k": {"top_k": 5},
    "thinking_disabled": {"reasoning": {"enabled": False}},
    "effort_none": {"reasoning": {"effort": "none"}}, "effort_high": {"reasoning": {"effort": "high"}},
    PREFILL: PREFILL, "max_tokens_128001": {"max_tokens": 128_001},
    "tools": {"tools": [{"type": "function"}]}, "unknown_field": {"frobnicate": True},
    "no_json_mode": {"response_format": {"type": "text"}},
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(JUDGE_MUTATIONS))
def test_judge_mutation_refused_by_the_client(cfg, name):
    base = judge_body(cfg)
    body = (mutate(base, PREFILL) if name == PREFILL else {**base, **JUDGE_MUTATIONS[name]})
    fake = FakeOpenRouter()
    with pytest.raises(RequestRefused):
        o_client(cfg, fake).send(body)
    assert fake.calls == []
    if name in ("thinking_disabled", "effort_none"):
        # The judge model is reasoning-mandatory (/api/v1/models): the documented 400.
        r = o_raw(fake, body)
        assert r.status_code == 400
        assert r.json()["error"]["message"] == fakes.MSG_REASONING_MANDATORY


def test_openrouter_sends_only_auto_and_judge_bodies(cfg):
    fake = FakeOpenRouter()
    client = o_client(cfg, fake)
    for body in ({"model": CLAUDE_SLUGS[0], "max_tokens": 16000,
                  "messages": [{"role": "user", "content": "q"}]},
                 {k: v for k, v in judge_body(cfg).items() if k != "messages"}, ["not", "a dict"]):  # fmt: skip
        with pytest.raises(RequestRefused):
            client.send(body)
    assert fake.calls == []


# ---------------------------------------------------------------- Anthropic responses


@pytest.mark.parametrize("after_output", [False, True])
@pytest.mark.parametrize("category", ["cyber", None, "bio"])
def test_anthropic_refusal_gives_empty_text_category_and_block_count(cfg, after_output, category):
    fake = FakeAnthropic()
    fake.push(fakes.refusal(after_output=after_output, category=category))
    reply = a_client(cfg, fake).send(claude_body(cfg, SONNET, "chat"))
    assert reply.text == "" and reply.stop == "refusal" and reply.refused
    assert reply.refusal_category == category
    assert reply.output_blocks == (2 if after_output else 0)
    assert not reply.stopped_at_limit


def test_anthropic_refusal_category_is_a_short_code_only():
    def handler(stop_details):
        def h(request):
            return httpx.Response(200, json={
                "model": HAIKU, "content": [], "stop_reason": "refusal",
                "stop_details": stop_details, "usage": {"input_tokens": 1, "output_tokens": 0}})
        return h  # fmt: skip

    body = AnthropicClient.body(HAIKU, "q", 16000)
    for sd, want in (({"type": "refusal", "category": f"Echo {MARKER_PROMPT}"}, "unrecognised"),
                     (None, "unrecognised"), ({"type": "refusal"}, "unrecognised"),
                     ({"category": 7}, "unrecognised"), ({"category": "cryptanalysis"},
                                                         "cryptanalysis")):  # fmt: skip
        reply = handler_client("anthropic", handler(sd)).send(body)
        assert reply.refusal_category == want and reply.text == ""


def test_anthropic_stop_at_max_tokens_with_only_thinking(cfg):
    fake = FakeAnthropic()
    fake.push(fakes.stop_at_limit())
    reply = a_client(cfg, fake).send(claude_body(cfg, OPUS, "code"))
    assert reply.text == "" and reply.stop == "max_tokens" and reply.stopped_at_limit
    assert reply.usage["output_tokens"] == 21333


def test_anthropic_text_blocks_only_never_thinking():
    def h(request):
        return httpx.Response(200, json={"model": HAIKU, "stop_reason": "end_turn", "content": [
            {"type": "thinking", "thinking": "SECRET THINKING", "signature": "s"},
            {"type": "redacted_thinking", "data": "xx"},
            {"type": "text", "text": "A"}, {"type": "text", "text": "B"}],
            "usage": {"input_tokens": 1, "output_tokens": 9}})  # fmt: skip

    reply = handler_client("anthropic", h).send(AnthropicClient.body(HAIKU, "q", 16000))
    assert reply.text == "AB" and reply.output_blocks == 4


def test_anthropic_only_type_text_blocks_count_even_with_a_text_key():
    """Synthetic: a non-text block that carries a `text` key (not a documented shape) is still
    excluded; only type "text" blocks make the answer."""
    def h(request):
        return httpx.Response(200, json={"model": HAIKU, "stop_reason": "end_turn", "content": [
            {"type": "thinking", "thinking": "t", "text": MARKER_ANSWER, "signature": "s"},
            {"type": "text", "text": "A"}],
            "usage": {"input_tokens": 1, "output_tokens": 9}})  # fmt: skip

    reply = handler_client("anthropic", h).send(AnthropicClient.body(HAIKU, "q", 16000))
    assert reply.text == "A" and reply.output_blocks == 2


def test_reprs_show_short_codes_only():
    err = ClientError("http_429", 429, True, usage={"x": MARKER_ANSWER}, generation_id="gen-1")
    assert repr(err) == "ClientError('http_429', http_status=429)"
    assert repr(AnthropicClient(MARKER_KEY, timeout_s=1)) == "AnthropicClient()"
    assert repr(OpenRouterClient(MARKER_KEY, timeout_s=1)) == "OpenRouterClient()"

@pytest.mark.parametrize("stop", ["tool_use", "pause_turn", "stop_sequence",
                                  "model_context_window_exceeded", None, 5])  # fmt: skip
def test_anthropic_unexpected_stop_is_a_client_error_with_usage(stop):
    usage = {"input_tokens": 10, "output_tokens": 20}

    def h(request):
        return httpx.Response(200, json={"model": HAIKU, "stop_reason": stop, "usage": usage,
                                         "content": [{"type": "text", "text": MARKER_ANSWER}]})

    with pytest.raises(ClientError) as e:
        handler_client("anthropic", h).send(AnthropicClient.body(HAIKU, "q", 16000))
    err = e.value
    assert err.kind == "unexpected_stop" and err.http_status == 200 and err.usage == usage
    assert not err.retryable and MARKER_ANSWER not in repr(vars(err))


@pytest.mark.parametrize("status, etype, outcome", [
    (400, "invalid_request_error", HARD_STOP), (401, "authentication_error", HARD_STOP),
    (403, "permission_error", HARD_STOP), (404, "not_found_error", HARD_STOP),
    (402, "billing_error", HARD_STOP), (413, "request_too_large", HARD_STOP),
    (409, "conflict_error", RETRYABLE), (429, "rate_limit_error", RETRYABLE),
    (500, "api_error", RETRYABLE), (529, "overloaded_error", RETRYABLE),
])  # fmt: skip
def test_anthropic_errors_carry_status_type_and_outcome(cfg, status, etype, outcome):
    fake = FakeAnthropic()
    fake.push(fakes.http_error(status, message=MARKER_MESSAGE))
    with pytest.raises(ClientError) as e:
        a_client(cfg, fake).send(claude_body(cfg, HAIKU, "chat"))
    err = e.value
    assert (err.kind, err.http_status, err.error_type, err.outcome) == (
        f"http_{status}", status, etype, outcome)
    assert err.retryable == (outcome == RETRYABLE) and err.hard_stop == (outcome == HARD_STOP)
    assert MARKER_MESSAGE not in str(err) + repr(err) + repr(vars(err))


def test_anthropic_documented_validation_400_reaches_the_client_as_a_hard_stop(cfg):
    fake = FakeAnthropic(data_retention=False)  # Opus 5.6 needs 30-day retention
    with pytest.raises(ClientError) as e:
        a_client(cfg, fake).send(claude_body(cfg, OPUS, "chat"))
    assert e.value.http_status == 400 and e.value.error_type == "invalid_request_error"
    assert e.value.hard_stop and fakes.MSG_DATA_RETENTION not in repr(vars(e.value))


def test_anthropic_bad_key_is_a_401_hard_stop(cfg):
    with pytest.raises(ClientError) as e:
        a_client(cfg, FakeAnthropic(), key="sk-ant-api03-wrong").send(claude_body(cfg, HAIKU, "chat"))
    assert e.value.http_status == 401 and e.value.hard_stop


@pytest.mark.parametrize("should_retry, retry_after, retryable, wait", [
    (None, None, True, None), (True, 30, True, 30.0), (False, 30, False, None),
    (None, 60, True, 60.0), (None, 61, True, None), (None, 0, True, 0.0),
])  # fmt: skip
def test_retry_headers(cfg, should_retry, retry_after, retryable, wait):
    for kind in ("anthropic", "openrouter"):
        fake = FakeAnthropic() if kind == "anthropic" else FakeOpenRouter()
        fake.push(fakes.http_error(529 if kind == "anthropic" else 503, retry_after=retry_after,
                                   should_retry=should_retry))  # fmt: skip
        client = a_client(cfg, fake) if kind == "anthropic" else o_client(cfg, fake)
        body = claude_body(cfg, HAIKU, "chat") if kind == "anthropic" else auto_body(cfg, "chat")
        with pytest.raises(ClientError) as e:
            client.send(body)
        assert e.value.retryable == retryable and e.value.retry_after_s == wait
        assert e.value.outcome == RETRYABLE


def test_retry_after_that_is_not_a_number_is_ignored():
    def h(request):
        return httpx.Response(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"},
                              json={"error": "slow down"})  # fmt: skip

    with pytest.raises(ClientError) as e:
        handler_client("anthropic", h).send(AnthropicClient.body(HAIKU, "q", 16000))
    assert e.value.retryable and e.value.retry_after_s is None and e.value.error_type is None


@pytest.mark.parametrize("exc", [httpx.ConnectError, httpx.ConnectTimeout])
@pytest.mark.parametrize("kind", ["anthropic", "openrouter"])
def test_connection_never_established_is_connect_error_retryable_unsent(kind, exc, cfg):
    def h(request):
        raise exc("refused", request=request)

    body = claude_body(cfg, HAIKU, "chat") if kind == "anthropic" else auto_body(cfg, "chat")
    with pytest.raises(ClientError) as e:
        handler_client(kind, h).send(body)
    err = e.value
    assert (err.kind, err.http_status, err.retryable, err.sent) == ("connect_error", None, True,
                                                                    False)  # fmt: skip
    assert err.outcome is None and err.__cause__ is None and err.__suppress_context__


def test_fake_connect_error_and_timeout_reach_the_client(cfg):
    fake = FakeAnthropic()
    fake.push(fakes.timeout(), fakes.connect_error())
    client = a_client(cfg, fake)
    with pytest.raises(ClientError) as e:
        client.send(claude_body(cfg, HAIKU, "chat"))
    assert e.value.kind == "timeout" and e.value.retryable and e.value.sent
    with pytest.raises(ClientError) as e:
        client.send(claude_body(cfg, HAIKU, "chat"))
    assert e.value.kind == "connect_error" and e.value.retryable and not e.value.sent


def test_a_broken_connection_after_sending_is_not_retryable():
    def h(request):
        raise httpx.RemoteProtocolError("peer closed", request=request)

    with pytest.raises(ClientError) as e:
        handler_client("anthropic", h).send(AnthropicClient.body(HAIKU, "q", 16000))
    assert e.value.kind == "network_error" and not e.value.retryable and e.value.sent


# ---------------------------------------------------------------- OpenRouter responses


@pytest.mark.parametrize("after_output", [False, True])
def test_openrouter_refusal_gives_empty_text(cfg, after_output):
    fake = FakeOpenRouter()
    fake.push(fakes.refusal(after_output=after_output))
    reply = o_client(cfg, fake).send(auto_body(cfg, "chat"))
    assert reply.text == "" and reply.stop == "content_filter" and reply.refused
    assert reply.usage is not None and reply.generation_id


def test_openrouter_message_refusal_alone_gives_empty_text():
    def h(request):
        return httpx.Response(200, json={"id": "gen-1", "model": CLAUDE_SLUGS[0], "choices": [{
            "finish_reason": "stop", "message": {"role": "assistant", "content": MARKER_ANSWER,
                                                 "refusal": "I can't help."}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "cost": 0}})  # fmt: skip

    reply = handler_client("openrouter", h).send(OpenRouterClient.auto_body(CLAUDE_SLUGS, "q", 16000))
    assert reply.text == "" and reply.refused


def test_openrouter_content_filter_alone_gives_empty_text():
    """finish_reason content_filter with message.refusal null and content set: still a refusal
    (the finish reason alone decides; scripted shape, the fake always sets message.refusal)."""
    def h(request):
        return httpx.Response(200, json={"id": "gen-1", "model": CLAUDE_SLUGS[0], "choices": [{
            "finish_reason": "content_filter", "message": {
                "role": "assistant", "content": MARKER_ANSWER, "refusal": None}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "cost": 0}})  # fmt: skip

    reply = handler_client("openrouter", h).send(OpenRouterClient.auto_body(CLAUDE_SLUGS, "q", 16000))
    assert reply.text == "" and reply.refused and reply.stop == "content_filter"

def test_openrouter_answer_is_message_content_never_reasoning():
    def h(request):
        return httpx.Response(200, json={"id": "gen-1", "model": CLAUDE_SLUGS[1], "choices": [{
            "finish_reason": "stop", "message": {
                "role": "assistant", "content": None, "refusal": None,
                "reasoning": MARKER_ANSWER, "reasoning_details": [{"text": MARKER_ANSWER}]}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "cost": 0}})  # fmt: skip

    reply = handler_client("openrouter", h).send(OpenRouterClient.auto_body(CLAUDE_SLUGS, "q", 16000))
    assert reply.text == "" and not reply.refused and MARKER_ANSWER not in repr(reply.text)


@pytest.mark.parametrize("where", ["top", "choice"])
@pytest.mark.parametrize("code, etype, outcome", [
    (502, None, RETRYABLE), (429, None, RETRYABLE), (400, None, HARD_STOP),
    (402, None, HARD_STOP), (403, "content_policy_violation", POLICY_REFUSAL),
    (403, "refusal", POLICY_REFUSAL), (403, "guardrail", HARD_STOP),
])  # fmt: skip
def test_openrouter_200_with_error(cfg, where, code, etype, outcome):
    fake = FakeOpenRouter()
    fake.push(fakes.error_in_200(code, where=where, error_type=etype, message=MARKER_MESSAGE))
    with pytest.raises(ClientError) as e:
        o_client(cfg, fake).send(auto_body(cfg, "chat"))
    err = e.value
    want_type = etype or fakes.OR_ERROR_TYPES.get(code, "unmapped")
    assert (err.kind, err.http_status, err.error_type, err.outcome, err.in_200) == (
        f"http_{code}", code, want_type, outcome, True)
    assert err.retryable == (outcome == RETRYABLE)
    assert err.generation_id and err.generation_id.startswith("gen-fake-")
    assert (err.usage is not None) == (where == "choice")  # usage comes with the choice error
    assert MARKER_MESSAGE not in str(err) + repr(err) + repr(vars(err))


def test_openrouter_200_with_error_without_metadata(cfg):
    fake = FakeOpenRouter(error_metadata=False)
    fake.push(fakes.error_in_200(503, where="choice"))
    with pytest.raises(ClientError) as e:
        o_client(cfg, fake).send(judge_body(cfg))
    assert e.value.http_status == 503 and e.value.error_type is None and e.value.retryable


def test_openrouter_200_with_error_honours_x_should_retry_false():
    def h(request):
        return httpx.Response(200, headers={"x-should-retry": "false"}, json={
            "id": "gen-1", "error": {"code": 502, "message": "m"}})

    with pytest.raises(ClientError) as e:
        handler_client("openrouter", h).send(OpenRouterClient.auto_body(CLAUDE_SLUGS, "q", 16000))
    assert e.value.outcome == RETRYABLE and not e.value.retryable


def _or200(error=None, finish="stop", top=False):
    def h(request):
        if top:
            return httpx.Response(200, json={"id": "gen-9", "error": error})
        choice = {"finish_reason": finish, "message": {"role": "assistant", "content": "partial"}}
        if error is not None:
            choice["error"] = error
        return httpx.Response(200, json={"id": "gen-9", "model": CLAUDE_SLUGS[0],
                                         "choices": [choice], "usage": {"prompt_tokens": 3}})
    return h


@pytest.mark.parametrize("make", [
    lambda: _or200({"message": MARKER_MESSAGE}, top=True),  # no code
    lambda: _or200({"code": 200, "message": MARKER_MESSAGE}, top=True),
    lambda: _or200({"code": 600, "message": MARKER_MESSAGE}, top=True),
    lambda: _or200({"code": "502", "message": MARKER_MESSAGE}, top=True),
    lambda: _or200({"code": True, "message": MARKER_MESSAGE}, top=True),
    lambda: _or200({"message": MARKER_MESSAGE}, finish="error"),
    lambda: _or200({"code": 200, "message": MARKER_MESSAGE}),
    lambda: _or200({"code": 600, "message": MARKER_MESSAGE}),
    lambda: _or200(None, finish="error"),  # finish_reason error, no error object at all
    lambda: _or200(MARKER_MESSAGE, top=True),  # an error that is not an object
], ids=["top-no-code", "top-200", "top-600", "top-str", "top-bool", "choice-no-code",
        "choice-200", "choice-600", "finish-error", "top-text"])  # fmt: skip
def test_openrouter_200_with_error_and_bad_code_is_a_hard_stop(make, caplog):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(ClientError) as e:  # never a ValueError from classify_error
        handler_client("openrouter", make()).send(OpenRouterClient.auto_body(CLAUDE_SLUGS, "q",
                                                                             16000))  # fmt: skip
    err = e.value
    assert err.kind == "error_in_200_bad_code" and err.hard_stop and not err.retryable
    assert err.http_status == 200 and err.in_200 and err.generation_id == "gen-9"
    assert MARKER_MESSAGE not in str(err) + repr(err) + repr(vars(err)) + caplog.text


def test_classify_error_still_refuses_what_the_client_turns_into_a_hard_stop():
    from ecoroute.m2.schema import classify_error

    for code in (200, 600, None):
        with pytest.raises(ValueError):
            classify_error("openrouter", code)


@pytest.mark.parametrize("status, etype, outcome", [
    (400, "invalid_request", HARD_STOP), (401, "authentication", HARD_STOP),
    (402, "payment_required", HARD_STOP), (403, "content_policy_violation", POLICY_REFUSAL),
    (403, "permission_denied", HARD_STOP), (404, "not_found", HARD_STOP),
    (408, "timeout", RETRYABLE), (429, "rate_limit_exceeded", RETRYABLE),
    (502, "provider_unavailable", RETRYABLE), (503, "provider_overloaded", RETRYABLE),
])  # fmt: skip
def test_openrouter_http_errors_carry_status_type_and_outcome(cfg, status, etype, outcome):
    fake = FakeOpenRouter()
    fake.push(fakes.http_error(status, error_type=etype, message=MARKER_MESSAGE))
    with pytest.raises(ClientError) as e:
        o_client(cfg, fake).send(auto_body(cfg, "code"))
    err = e.value
    assert (err.http_status, err.error_type, err.outcome, err.in_200) == (status, etype, outcome,
                                                                          False)  # fmt: skip
    assert MARKER_MESSAGE not in repr(vars(err))


def test_openrouter_no_eligible_auto_model_is_a_404_hard_stop(cfg):
    fake = FakeOpenRouter(auto_pool=("openai/gpt-6.3-astra",))
    with pytest.raises(ClientError) as e:
        o_client(cfg, fake).send(auto_body(cfg, "chat"))
    assert e.value.http_status == 404 and e.value.error_type == "not_found" and e.value.hard_stop


def test_error_type_that_is_not_a_short_code_is_never_copied():
    def h(request):
        return httpx.Response(400, json={"type": "error", "error": {
            "type": f"Echo {MARKER_PROMPT}", "message": MARKER_MESSAGE}})

    with pytest.raises(ClientError) as e:
        handler_client("anthropic", h).send(AnthropicClient.body(HAIKU, "q", 16000))
    assert e.value.error_type == "unrecognised" and e.value.hard_stop


@pytest.mark.parametrize("status", [204, 302])
def test_a_status_outside_200_and_400_599_is_handled_without_value_error(status):
    def h(request):
        return httpx.Response(status)

    for kind in ("anthropic", "openrouter"):
        body = (AnthropicClient.body(HAIKU, "q", 16000) if kind == "anthropic"
                else OpenRouterClient.auto_body(CLAUDE_SLUGS, "q", 16000))  # fmt: skip
        with pytest.raises(ClientError) as e:
            handler_client(kind, h).send(body)
        assert e.value.hard_stop


# ---------------------------------------------------------------- timeouts and transports


def test_per_request_timeouts(cfg):
    seen = []

    def h(request):
        seen.append(request.extensions["timeout"]["read"])
        body = request.read()
        if b"openrouter/auto" in body:
            return httpx.Response(200, json={"id": "g", "model": CLAUDE_SLUGS[0], "choices": [
                {"finish_reason": "stop", "message": {"content": "x"}}], "usage": {}})
        return httpx.Response(200, json={"id": "g", "model": cfg["judge"]["model"], "choices": [
            {"finish_reason": "stop", "message": {"content": "{}"}}], "usage": {}})

    client = OpenRouterClient("k", timeout_s=cfg["calls"]["timeout_s"], transport=httpx.MockTransport(h))
    client.send(auto_body(cfg, "chat"))
    client.send(judge_body(cfg))
    assert seen == [600, 120] == [cfg["calls"]["timeout_s"], cfg["judge"]["timeout_s"]]
    seen.clear()

    def a(request):
        seen.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"model": HAIKU, "stop_reason": "end_turn",
                                         "content": [], "usage": {}})

    AnthropicClient("k", timeout_s=cfg["calls"]["timeout_s"],
                    transport=httpx.MockTransport(a)).send(claude_body(cfg, HAIKU, "chat"))
    assert seen == [600]


def test_real_transports_set_so_keepalive():
    opt = (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for client in (AnthropicClient("k", timeout_s=1), OpenRouterClient("k", timeout_s=1)):
        pool = client._http._transport._pool
        assert opt in list(pool._socket_options)
        client.close()


# ---------------------------------------------------------------- rule 3


def test_no_key_prompt_answer_or_message_in_errors_or_logs(cfg, caplog):
    caplog.set_level(logging.DEBUG)
    prompt = f"Please explain {MARKER_PROMPT}."
    errors = []
    fa = FakeAnthropic(api_keys=(MARKER_KEY,))
    fa.push(fakes.http_error(500, message=MARKER_MESSAGE), fakes.http_error(400, message=MARKER_MESSAGE),
            fakes.ok(text=MARKER_ANSWER), fakes.refusal(after_output=True), fakes.timeout(),
            fakes.connect_error())  # fmt: skip
    ac = a_client(cfg, fa, key=MARKER_KEY)
    fo = FakeOpenRouter(api_keys=(MARKER_KEY,))
    fo.push(fakes.http_error(403, error_type="content_policy_violation", message=MARKER_MESSAGE),
            fakes.error_in_200(502, where="choice", message=MARKER_MESSAGE),
            fakes.error_in_200(400, message=MARKER_MESSAGE), fakes.ok(text=MARKER_ANSWER),
            fakes.refusal(after_output=True))  # fmt: skip
    oc = o_client(cfg, fo, key=MARKER_KEY)
    replies = []
    for _ in range(6):
        try:
            replies.append(ac.send(claude_body(cfg, SONNET, "chat", prompt)))
        except ClientError as e:
            errors.append(e)
    for _ in range(5):
        try:
            replies.append(oc.send(auto_body(cfg, "chat", prompt)))
        except ClientError as e:
            errors.append(e)
    for bad in (MARKER_KEY, "sk-ant-oat01-" + MARKER_KEY):
        try:
            AnthropicClient(bad, timeout_s=1).send({"model": prompt})
        except (RequestRefused, ValueError) as e:
            errors.append(e)
    assert len(errors) == 4 + 3 + 2 and len(replies) == 4
    assert [r.text for r in replies] == [MARKER_ANSWER, "", MARKER_ANSWER, ""]  # refusals: ""
    texts = [caplog.text, repr(ac), repr(oc)]
    for e in errors:
        texts += [str(e), repr(e), repr(getattr(e, "__dict__", {})), repr(e.args)]
        assert e.__cause__ is None
    for t in texts:
        for marker in (MARKER_KEY, MARKER_PROMPT, MARKER_MESSAGE, MARKER_ANSWER):
            assert marker not in t


def test_reply_fields_match_what_billing_needs():
    names = [f for f in Reply.__dataclass_fields__]
    assert names == ["text", "usage", "stop", "served_model", "http_status", "generation_id",
                     "refusal_category", "output_blocks", "refused"]  # fmt: skip
