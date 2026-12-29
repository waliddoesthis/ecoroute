"""Anthropic Messages endpoint (/v1/messages), the path Claude Code uses."""

import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ecoroute.gateway import AnthropicBackend, EchoBackend, EchoMessagesBackend, create_app
from ecoroute.gateway.anthropic import (
    IMAGE_TOKENS,
    human_prompt,
    match_requested,
    request_tokens,
    scan_blocks,
)
from ecoroute.predictors import ModelMeanPredictor
from ecoroute.routing.pricing import request_cost
from ecoroute.service import EcoRoute

AWS = "AKIA" + "IOSFODNN7" + "EXAMPLE"
PROVIDERS = {
    "anthropic": {"anthropic_base_url": "https://anthropic.test", "api_key_env": "ANTHROPIC_KEY"},
    "local": {"base_url": "http://local.test/v1", "api_key_env": None},
}
CATALOG = [
    {"name": "local-8b", "provider": "local", "api_id": "llama", "clearance": "restricted",
     "anchor": {"model": "a"}},
    {"name": "claude-haiku-4-5", "provider": "anthropic", "api_id": "claude-haiku-4-5",
     "clearance": "internal", "price_out_per_mtok": 5.0, "anchor": {"model": "b"}},
    {"name": "claude-opus-5-5", "provider": "anthropic", "api_id": "claude-opus-5-5",
     "clearance": "internal", "price_out_per_mtok": 25.0, "anchor": {"model": "c"}},
]  # fmt: skip


class Upstream:
    """Fake api.anthropic.com: records requests, can refuse some models with a 400."""

    def __init__(self, refuse=()):
        self.calls, self.refuse = [], dict(refuse)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append((request.url.path, body, dict(request.headers)))
        if request.url.path.endswith("count_tokens"):
            return httpx.Response(200, json={"input_tokens": 7})
        rule = self.refuse.get(body["model"])
        if rule and rule(body, request.headers):
            return httpx.Response(400, json={"type": "error", "error": {"message": "nope"}})
        if body.get("stream"):
            sse = b'event: message_start\ndata: {"type":"message_start"}\n\n'
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"id": "msg_1", "type": "message", "model": body["model"], "content": []},
            headers={"retry-after": "3", "anthropic-ratelimit-requests-remaining": "9"},
        )


def make_client(upstream, p=(0.99, 0.95, 0.97), env=None, caller_keys_only=False):
    base = ModelMeanPredictor().fit(np.zeros((2, 3)), np.array([p, p]), ["a", "b", "c"])
    eco = EcoRoute(base, "fake", CATALOG)
    eco.embed = lambda texts: np.zeros((len(texts), 3), np.float32)
    backend = AnthropicBackend(
        PROVIDERS,
        env=env or {"ANTHROPIC_KEY": "server-key"},
        caller_keys_only=caller_keys_only,
        transport=httpx.MockTransport(upstream),
    )
    return TestClient(create_app(eco, EchoBackend(), messages_backend=backend, providers=PROVIDERS))


def send(client, content, model="claude-opus-5-5", headers=None, **kw):
    body = {"model": model, "max_tokens": 100, "messages": [{"role": "user", "content": content}]}
    return client.post("/v1/messages", json={**body, **kw}, headers=headers or {})


def test_routes_to_cheapest_qualifying_claude_model_never_to_non_messages_model():
    up = Upstream()
    r = send(make_client(up), "what is 2+2?")
    assert r.status_code == 200
    # local-8b is cheaper and most likely to succeed, but cannot take Messages requests.
    assert up.calls[0][1]["model"] == "claude-haiku-4-5"
    assert r.headers["x-ecoroute-model"] == "claude-haiku-4-5"
    assert r.headers["retry-after"] == "3"
    assert r.headers["anthropic-ratelimit-requests-remaining"] == "9"


def test_hard_prompt_goes_to_the_bigger_model():
    up = Upstream()
    send(make_client(up, p=(0.5, 0.6, 0.95)), "prove it")
    assert up.calls[0][1]["model"] == "claude-opus-5-5"


def test_request_for_the_cheapest_model_stays_on_it():
    up = Upstream()
    send(make_client(up, p=(0.5, 0.6, 0.95)), "title this chat", model="claude-haiku-4-5-2025")
    assert up.calls[0][1]["model"] == "claude-haiku-4-5"


def test_caller_key_and_headers_are_forwarded_and_win_over_server_key():
    up = Upstream()
    hdrs = {"x-api-key": "callers-own", "anthropic-beta": "x-1", "anthropic-version": "2023-06-01"}
    send(make_client(up), "hi", headers=hdrs)
    sent = up.calls[0][2]
    assert sent["x-api-key"] == "callers-own"
    assert sent["anthropic-beta"] == "x-1"


def test_server_key_used_only_when_not_hosted():
    up = Upstream()
    send(make_client(up), "hi")
    assert up.calls[0][2]["x-api-key"] == "server-key"
    # Hosted: a request with no caller key is refused locally (401) instead of being
    # forwarded keyless, so the server key is never used and nothing is sent upstream.
    up = Upstream()
    r = send(make_client(up, caller_keys_only=True), "hi")
    assert r.status_code == 401 and up.calls == []
    assert "server-key" not in r.text


def _secret_conversation():
    return [
        {"role": "user", "content": "read my config"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read",
                                           "input": {"path": "x"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                      "content": f"aws_key = {AWS}"}]},
    ]  # fmt: skip


def test_secret_in_tool_result_is_redacted_before_it_leaves_and_restored_after():
    class Echo(Upstream):
        def __call__(self, request):
            body = json.loads(request.content)
            self.calls.append((request.url.path, body, dict(request.headers)))
            seen = body["messages"][-1]["content"][0]["content"]
            tag = seen.split("= ")[1]
            content = [
                {"type": "text", "text": f"the key is {tag}"},
                {"type": "tool_use", "id": "w", "name": "Write", "input": {"content": tag}},
            ]
            return httpx.Response(200, json={"type": "message", "content": content})

    up = Echo()
    body = {"model": "claude-opus-5-5", "max_tokens": 10, "messages": _secret_conversation()}
    r = make_client(up).post("/v1/messages", json=body)
    assert r.status_code == 200
    assert AWS not in json.dumps(up.calls[0][1])  # never left the gateway
    assert "AWS" in r.headers["x-ecoroute-redacted"].upper()
    out = r.json()["content"]
    assert out[0]["text"] == f"the key is {AWS}" and out[1]["input"]["content"] == AWS


def test_no_redact_refuses_and_caller_label_is_never_redacted_away():
    base = ModelMeanPredictor().fit(np.zeros((2, 3)), np.ones((2, 3)), ["a", "b", "c"])
    eco = EcoRoute(base, "fake", CATALOG)
    eco.embed = lambda texts: np.zeros((len(texts), 3), np.float32)
    up = Upstream()
    backend = AnthropicBackend(PROVIDERS, env={}, transport=httpx.MockTransport(up))
    app = create_app(eco, EchoBackend(), messages_backend=backend, providers=PROVIDERS,
                     redact=False)  # fmt: skip
    body = {"model": "claude-opus-5-5", "max_tokens": 10, "messages": _secret_conversation()}
    assert TestClient(app).post("/v1/messages", json=body).status_code == 403
    r = send(make_client(up), "hello", headers={"x-ecoroute-min-level": "restricted"})
    assert r.status_code == 403 and up.calls == []


def test_stream_restores_placeholder_split_across_deltas():
    import asyncio

    from ecoroute.gateway.redaction import placeholder, restore_stream

    tag = placeholder("aws_access_key", AWS)
    events = [
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": "key " + tag[:7]}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": tag[7:] + " ok"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_delta", "index": 1,
         "delta": {"type": "input_json_delta", "partial_json": '{"v": "' + tag[:3]}},
        {"type": "content_block_delta", "index": 1,
         "delta": {"type": "input_json_delta", "partial_json": tag[3:] + '"}'}},
        {"type": "content_block_stop", "index": 1},
    ]  # fmt: skip
    raw = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()

    async def chunks():
        for i in range(0, len(raw), 17):  # arbitrary network chunking
            yield raw[i : i + 17]

    async def collect():
        return b"".join([c async for c in restore_stream(chunks(), {tag: AWS})])

    out = asyncio.run(collect()).decode()
    text, js = "", ""
    for block in out.split("\n\n"):
        if "data:" not in block:
            continue
        d = json.loads(block.split("data:", 1)[1])
        if d["type"] == "content_block_delta":
            text += d["delta"].get("text", "")
            js += d["delta"].get("partial_json", "")
    assert text == f"key {AWS} ok" and json.loads(js) == {"v": AWS}


def test_refused_setting_is_retried_without_it_then_on_requested_model():
    up = Upstream(refuse={"claude-haiku-4-5": lambda body, h: "thinking" in body})
    r = send(make_client(up), "hi", thinking={"type": "adaptive"})
    assert r.status_code == 200
    assert [c[1]["model"] for c in up.calls] == ["claude-haiku-4-5", "claude-haiku-4-5"]
    assert "thinking" not in up.calls[1][1]
    assert "without optional settings" in r.headers["x-ecoroute-reason"]

    up = Upstream(refuse={"claude-haiku-4-5": lambda body, h: True})
    r = send(make_client(up), "hi", thinking={"type": "adaptive"})
    assert r.status_code == 200
    assert [c[1]["model"] for c in up.calls][-1] == "claude-opus-5-5"
    assert "thinking" in up.calls[-1][1]


def test_other_errors_pass_through_unchanged():
    def down(request):
        return httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error"}})

    r = send(make_client(down), "hi")
    assert r.status_code == 529 and "overloaded_error" in r.text


def test_streaming_passes_events_through():
    up = Upstream()
    r = send(make_client(up), "hi", stream=True)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert "message_start" in r.text


def test_count_tokens_forwarded():
    up = Upstream()
    r = make_client(up).post(
        "/v1/messages/count_tokens",
        json={"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.json() == {"input_tokens": 7} and up.calls[0][0] == "/v1/messages/count_tokens"


def test_route_endpoint_can_limit_to_messages_models():
    client = make_client(Upstream())
    body = {"messages": [{"role": "user", "content": "what is 2+2?"}]}
    assert client.post("/route", json=body).json()["model"] == "local-8b"
    r = client.post("/route", json=body, headers={"x-ecoroute-api": "messages"})
    assert r.json()["model"] == "claude-haiku-4-5"


def test_dry_run_backend_answers_in_messages_format():
    base = ModelMeanPredictor().fit(np.zeros((2, 3)), np.ones((2, 3)), ["a", "b", "c"])
    eco = EcoRoute(base, "fake", CATALOG)
    eco.embed = lambda texts: np.zeros((len(texts), 3), np.float32)
    app = create_app(
        eco, EchoBackend(), messages_backend=EchoMessagesBackend(), providers=PROVIDERS
    )
    r = send(TestClient(app), "hi")
    assert r.json()["type"] == "message" and "would answer" in r.json()["content"][0]["text"]
    r = send(TestClient(app), "hi", stream=True)
    assert "message_stop" in r.text


def test_human_prompt_skips_tool_results_and_reminders():
    body = {
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "<system-reminder>ctx</system-reminder>"},
                {"type": "text", "text": "fix the bug"}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                          "content": "file text"}]},
        ],
        "system": [{"type": "text", "text": "You are Claude Code"}],
    }  # fmt: skip
    assert human_prompt(body) == "fix the bug"
    blocks = dict(scan_blocks(body))
    assert blocks == {"fix the bug": True, "ok": False, "file text": False}
    assert "You are Claude Code" in dict(scan_blocks(body, include_system=True))


def test_match_requested_by_family():
    pool = [m for m in CATALOG if m["provider"] == "anthropic"]
    assert match_requested("claude-haiku-4-5-20251001", pool)["name"] == "claude-haiku-4-5"
    assert match_requested("ecoroute/auto", pool) is None


# Whole-request cost: prices from configs/models.yaml (official page, checked 2026-12-29).
PRICED = [
    {**CATALOG[1], "price_in_per_mtok": 1.0, "price_cache_write_5m_per_mtok": 1.25,
     "price_cache_write_1h_per_mtok": 2.0},
    {**CATALOG[2], "price_in_per_mtok": 4.0, "price_out_per_mtok": 20.0,
     "price_cache_write_5m_per_mtok": 5.0, "price_cache_write_1h_per_mtok": 8.0},
]  # fmt: skip


def priced_client(upstream):
    """A client over PRICED that records each decision and what the quality score read."""
    base = ModelMeanPredictor().fit(np.zeros((2, 2)), np.array([[0.95, 0.97]] * 2), ["b", "c"])
    eco = EcoRoute(base, "fake", PRICED)
    seen = {"decisions": [], "embedded": []}

    def embed(texts):
        seen["embedded"] += list(texts)
        return np.zeros((len(texts), 3), np.float32)

    route = eco.route

    def recording_route(*a, **kw):
        d = route(*a, **kw)
        seen["decisions"].append(d)
        return d

    eco.embed, eco.route = embed, recording_route
    backend = AnthropicBackend(PROVIDERS, env={}, transport=httpx.MockTransport(upstream))
    app = create_app(eco, EchoBackend(), messages_backend=backend, providers=PROVIDERS)
    return TestClient(app), seen


def _tool_turn(prompt, result_text):
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "a.py"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": result_text}]},
    ]  # fmt: skip


def test_whole_request_tool_result_adds_its_tokens_to_the_cost():
    client, seen = priced_client(Upstream())
    small = {"model": "claude-opus-5-5", "max_tokens": 100,
             "messages": _tool_turn("fix the bug", "x")}  # fmt: skip
    big = {**small, "messages": _tool_turn("fix the bug", "y" * 400_000)}
    assert client.post("/v1/messages", json=small).status_code == 200
    assert client.post("/v1/messages", json=big).status_code == 200
    d_small, d_big = seen["decisions"]
    assert d_small.model == d_big.model == "claude-haiku-4-5"
    extra = d_big.chosen.cost.prompt_tokens - d_small.chosen.cost.prompt_tokens
    assert 99_000 <= extra <= 101_000  # 400k characters / 4
    # Haiku 4.5 input at $1 per million tokens: about $0.10 more.
    assert d_big.chosen.cost_usd - d_small.chosen.cost_usd == pytest.approx(0.1, rel=0.02)
    # The quality score still reads only what the human typed, embedded once (cached).
    assert seen["embedded"] == ["fix the bug"]


def test_whole_request_one_token_message_after_50k_tokens_of_history_costs_the_50k():
    client, seen = priced_client(Upstream())
    history = [
        {"role": "user", "content": "a" * 100_000},
        {"role": "assistant", "content": "b" * 100_000},
        {"role": "user", "content": "ok"},
    ]
    r = client.post(
        "/v1/messages", json={"model": "claude-opus-5-5", "max_tokens": 100, "messages": history}
    )
    assert r.status_code == 200
    d = seen["decisions"][0]
    assert d.chosen.cost.prompt_tokens == pytest.approx(50_000, abs=5)
    haiku = request_cost(PRICED[0], 50_000, out=100).usd
    assert d.chosen.cost_usd == pytest.approx(haiku, rel=0.001)
    last_only = request_cost(PRICED[0], 1, out=100).usd
    assert d.chosen.cost_usd > 50 * last_only


def test_whole_request_counts_system_tools_and_cache_prefix():
    body = {
        "tools": [{"name": "Read", "description": "d" * 3_996, "input_schema": {}}],
        "system": [{"type": "text", "text": "s" * 4_000, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "q" * 400},
            {"type": "image", "source": {"type": "base64", "data": "i" * 1_000_000}}]}],
    }  # fmt: skip
    t = request_tokens(body)
    # Tools (about 1,000 tokens) and system (1,000) are before the breakpoint.
    assert 2_000 <= t.cache_write <= 2_020 and t.cache_ttl == "5m"
    # 100 tokens of text plus one image at a flat estimate, not its base64 size.
    assert t.uncached_in == 100 + IMAGE_TOKENS
    assert t.estimated
    body["system"][0]["cache_control"]["ttl"] = "1h"
    assert request_tokens(body).cache_ttl == "1h"


def test_whole_request_cold_prefix_is_priced_as_a_cache_write_and_said_so():
    client, seen = priced_client(Upstream())
    body = {
        "model": "claude-opus-5-5", "max_tokens": 100,
        "system": [{"type": "text", "text": "s" * 40_000, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "fix the bug"}],
    }  # fmt: skip
    client.post("/v1/messages", json=body)
    d = seen["decisions"][0]
    assert d.chosen.cost.cache_write_usd == pytest.approx(10_000 * 1.25 / 1e6)
    assert "cold cache write" in d.explain()


def test_whole_request_explanation_says_estimate_with_its_baseline(caplog):
    caplog.set_level("DEBUG")
    client, seen = priced_client(Upstream())
    secret_ish = "zebra-quartz-history " * 5_000
    body = {"model": "claude-opus-5-5", "max_tokens": 100,
            "messages": _tool_turn("fix the bug", secret_ish)}  # fmt: skip
    r = client.post("/v1/messages", json=body)
    text = seen["decisions"][0].explain()
    assert "estimate" in text and "not measured" in text
    assert "input tokens (estimated as characters / 4" in text
    assert "100 output tokens assumed" in text
    # The saving line names its baseline and says it is an estimate.
    reason = r.headers["x-ecoroute-reason"]
    assert "Estimated" in reason and "cheaper than the priciest allowed model" in reason
    assert "claude-opus-5-5 (estimated $" in reason and "not a measured saving" in reason
    assert "Price basis (estimate)" in reason and "token counts estimated" in reason
    # Rule 3: neither the prompt nor the history is logged.
    assert "zebra-quartz" not in caplog.text and "fix the bug" not in caplog.text


def _claude_code_body(max_tokens=32_000):
    """A Claude Code-shaped request: cached system prompt, large max_tokens."""
    return {
        "model": "claude-opus-5-5", "max_tokens": max_tokens,
        "system": [{"type": "text", "text": "s" * 20_000, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "fix the bug"}],
    }  # fmt: skip


def _assert_reason_states_its_baseline(reason, out_tokens):
    assert f"assumes {out_tokens:,} output tokens (max_tokens" in reason
    assert "cache assumed cold" in reason
    assert "input tokens estimated as characters / 4" in reason
    assert "Price basis (estimate)" in reason
    assert reason.isascii() and "\n" not in reason and "\r" not in reason
    assert len(reason) < 800


def test_whole_request_reason_header_states_output_and_cache_assumptions():
    client, _seen = priced_client(Upstream())
    r = client.post("/v1/messages", json=_claude_code_body())
    assert r.status_code == 200
    _assert_reason_states_its_baseline(r.headers["x-ecoroute-reason"], 32_000)


def test_whole_request_reason_header_states_baseline_when_no_model_reaches_tau():
    up = Upstream()
    client = make_client(up, p=(0.1, 0.1, 0.2))
    r = client.post("/v1/messages", json=_claude_code_body(max_tokens=4_000))
    reason = r.headers["x-ecoroute-reason"]
    assert "No allowed model reaches tau" in reason
    _assert_reason_states_its_baseline(reason, 4_000)


def test_whole_request_growing_agent_turns_embed_the_prompt_once():
    client, seen = priced_client(Upstream())
    messages = [{"role": "user", "content": "fix the bug"}]
    for i in range(5):
        body = {"model": "claude-opus-5-5", "max_tokens": 100, "messages": list(messages)}
        assert client.post("/v1/messages", json=body).status_code == 200
        messages += [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": f"t{i}", "name": "Read", "input": {"n": i}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{i}", "content": "z" * 4_000}]},
        ]  # fmt: skip
    assert seen["embedded"] == ["fix the bug"]
    costs = [d.chosen.cost.prompt_tokens for d in seen["decisions"]]
    assert len(costs) == 5 and costs == sorted(costs) and costs[-1] > costs[0] + 3_900


def _pdf_body(raw: bytes, media_type="application/pdf"):
    import base64

    doc = {"type": "document",
           "source": {"type": "base64", "media_type": media_type,
                      "data": base64.b64encode(raw).decode()}}  # fmt: skip
    return {"messages": [{"role": "user", "content": [doc]}]}


def test_whole_request_pdf_is_priced_per_page_not_by_base64_size():
    from ecoroute.gateway.anthropic import PDF_PAGE_TOKENS

    pages = b"".join(b"%d 0 obj << /Type /Page /Parent 1 0 R >> endobj\n" % i for i in range(3))
    raw = b"%PDF-1.4\n1 0 obj << /Type /Pages /Count 3 >> endobj\n" + pages + b"\x00" * 3_000_000
    t = request_tokens(_pdf_body(raw))
    # Base64 of ~3 MB would be ~1M tokens; 3 pages are a few thousand each.
    assert t.total == 3 * PDF_PAGE_TOKENS and t.estimated
    assert t.total < 100_000  # stays below a 100k price tier
    # Page objects compressed away: the page tree's /Count is used.
    t = request_tokens(_pdf_body(b"%PDF-1.7\n<< /Type /Pages /Count 7 >>" + b"\x01" * 500_000))
    assert t.total == 7 * PDF_PAGE_TOKENS
    # Nothing readable: decoded size / 4, never the base64 length / 4.
    t = request_tokens(_pdf_body(b"\x02" * 400_000))
    assert t.total == 100_000
    # A base64 text document: its decoded size.
    t = request_tokens(_pdf_body(b"w" * 40_000, media_type="text/plain"))
    assert t.total == 10_000


def test_whole_request_cache_control_inside_tool_result_content_is_a_breakpoint():
    body = {"messages": [
        {"role": "user", "content": "q" * 4_000},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "text", "text": "a" * 8_000, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "b" * 400}]}]},
    ]}  # fmt: skip
    t = request_tokens(body)
    assert t.cache_write == 3_000 and t.uncached_in == 100


def test_whole_request_estimate_tolerates_malformed_messages():
    body = {
        "system": [{"type": "text", "text": None}],
        "messages": [
            "not an object", None, 7,
            {"role": "user", "content": [
                {"type": "text", "text": None}, {"type": "text"}, "loose string",
                {"type": "thinking", "thinking": None},
                {"type": "tool_use", "name": None, "input": None},
                {"type": "document", "source": None},
                {"type": "text", "text": "q" * 400}]},
        ],
    }  # fmt: skip
    t = request_tokens(body)
    assert t.total >= 100 and t.estimated


# Output baseline: the reason header says where the output token count came from.


def _chat(client, **kw):
    body = {"model": "ecoroute/auto", "messages": [{"role": "user", "content": "hello"}], **kw}
    return client.post("/v1/chat/completions", json=body)


def test_output_baseline_chat_without_max_tokens_says_default():
    client, _seen = priced_client(Upstream())
    r = _chat(client)
    assert r.status_code == 200
    reason = r.headers["x-ecoroute-reason"]
    assert "assumes 500 output tokens (default; no max_tokens given)" in reason
    assert "(max_tokens, all used)" not in reason


def test_output_baseline_chat_with_max_completion_tokens_names_that_field():
    client, _seen = priced_client(Upstream())
    r = _chat(client, max_completion_tokens=1_234)
    reason = r.headers["x-ecoroute-reason"]
    assert "assumes 1,234 output tokens (max_completion_tokens, all used)" in reason
    assert "(max_tokens, all used)" not in reason


def test_output_baseline_route_without_output_limit_says_default():
    base = ModelMeanPredictor().fit(np.zeros((2, 2)), np.array([[0.95, 0.97]] * 2), ["b", "c"])
    eco = EcoRoute(base, "fake", PRICED)
    eco.embed = lambda texts: np.zeros((len(texts), 3), np.float32)
    text = eco.route("hello").explain()
    assert "assumes 500 output tokens (default; no max_tokens given)" in text
    assert "max_tokens, all used" not in text
    # An explicit count from a caller is credited to the caller, not to max_tokens.
    text = eco.route("hello", out_tokens=900).explain()
    assert "assumes 900 output tokens (given by the caller)" in text


def test_output_baseline_messages_with_max_tokens_says_max_tokens():
    client, _seen = priced_client(Upstream())
    r = client.post("/v1/messages", json=_claude_code_body(max_tokens=32_000))
    assert "assumes 32,000 output tokens (max_tokens, all used)" in r.headers["x-ecoroute-reason"]


# PDF page estimate: bounded, never a crash, and object streams are read.


def _objstm_pdf(pages: int, padding: int = 0) -> bytes:
    """A PDF 1.5 whose page tree and page objects sit in a zlib-compressed object stream,
    as LaTeX writes them, padded with incompressible bytes (fonts, images)."""
    import random
    import zlib

    objs = b"1 0 obj << /Type /Pages /Kids [] /Count %d >> " % pages
    objs += b"".join(b"<< /Type /Page /Parent 1 0 R /MediaBox [0 0 612 792] >> "
                     for _ in range(pages))  # fmt: skip
    packed = zlib.compress(objs)
    head = b"5 0 obj << /Type /ObjStm /N %d /First 40 /Filter /FlateDecode /Length %d >>"
    return (b"%PDF-1.5\n" + head % (pages + 1, len(packed)) + b"\nstream\r\n" + packed
            + b"\r\nendstream\nendobj\n" + random.Random(0).randbytes(padding)
            + b"%EOF\n")  # fmt: skip


def test_pdf_object_streams_are_counted_not_priced_by_size():
    from ecoroute.gateway.anthropic import PDF_PAGE_TOKENS

    raw = _objstm_pdf(10, padding=800_000)
    assert b"/Type /Page " not in raw  # only visible after inflating
    t = request_tokens(_pdf_body(raw))
    assert t.total == 10 * PDF_PAGE_TOKENS == 46_000
    assert t.total < 100_000  # stays below a 100k price tier


def test_pdf_forged_page_count_is_bounded_and_never_fails():
    from ecoroute.gateway.anthropic import PDF_MAX_PAGES, PDF_PAGE_TOKENS

    cap = PDF_MAX_PAGES * PDF_PAGE_TOKENS
    t = request_tokens(_pdf_body(b"%PDF-1.7\n<< /Type /Pages /Count 999999999 >>"))
    assert 0 < t.total <= cap
    t = request_tokens(_pdf_body(b"%PDF-1.7\n<< /Type /Pages /Count 999999 >>"))
    assert t.total == cap
    t = request_tokens(_pdf_body(b"%PDF-1.7\n<< /Type /Pages /Count " + b"9" * 5_000 + b" >>"))
    assert 0 < t.total <= cap
    # No 500 from the endpoint either.
    client, _seen = priced_client(Upstream())
    body = {
        "model": "claude-opus-5-5",
        "max_tokens": 100,
        **_pdf_body(b"%PDF-1.7\n<< /Type /Pages /Count " + b"9" * 5_000 + b" >>"),
    }
    assert client.post("/v1/messages", json=body).status_code == 200
    # Nothing readable in a huge file: the fallback is capped too.
    t = request_tokens(_pdf_body(b"\x02" * (cap * 4 + 100_000)))
    assert t.total == cap


def test_pdf_zlib_bomb_stays_bounded_and_fast():
    import time
    import zlib

    from ecoroute.gateway.anthropic import PDF_MAX_PAGES, PDF_PAGE_TOKENS

    bomb = zlib.compress(b"\x00" * 200_000_000, 9)  # 200 MB of zeros, about 200 KB packed
    stream = b"<< /Type /ObjStm /Filter /FlateDecode >>\nstream\n" + bomb + b"\nendstream\n"
    raw = b"%PDF-1.5\n" + stream * 3 + b"<< /Type /ObjStm >>\nstream\nnot zlib\nendstream\n"
    t0 = time.perf_counter()
    t = request_tokens(_pdf_body(raw))
    assert time.perf_counter() - t0 < 5
    assert 0 < t.total <= PDF_MAX_PAGES * PDF_PAGE_TOKENS


def test_block_chars_never_fails_on_a_malformed_document():
    body = {"messages": [{"role": "user", "content": [
        {"type": "document", "source": {"type": "content", "data": 7}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                        "data": "%%%not base64"}},
        {"type": "text", "text": "ok"},
    ]}]}  # fmt: skip
    assert request_tokens(body).total >= 1
