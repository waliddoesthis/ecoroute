"""Anthropic Messages endpoint (/v1/messages), the path Claude Code uses."""

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml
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


def test_refused_request_logs_only_the_error_type_never_the_detail(caplog):
    # An upstream 400 can quote the prompt: the retry log names the type and status only.
    marker = "prompt-marker-kestrel-7731"

    def refuse_first(request):
        body = json.loads(request.content)
        if "thinking" in body:
            detail = {"type": "invalid_request_error", "message": f"bad input: {marker}"}
            return httpx.Response(400, json={"type": "error", "error": detail})
        return httpx.Response(200, json={"id": "m", "type": "message", "content": []})

    with caplog.at_level("DEBUG"):
        r = send(make_client(refuse_first), f"hi {marker}", thinking={"type": "adaptive"})
    assert r.status_code == 200
    assert "refused the request (400 invalid_request_error)" in caplog.text
    assert marker not in caplog.text and "bad input" not in caplog.text


@pytest.mark.parametrize(
    ("content", "shown"),
    [
        (b'{"type":"error","error":{"type":"invalid_request_error","message":"x"}}',
         "invalid_request_error"),
        (b'{"error":{"type":"secret words here"}}', "unknown error type"),
        (b"not json at all", "unknown error type"),
        (b'{"error":"flat"}', "unknown error type"),
    ],
)  # fmt: skip
def test_upstream_error_type_never_returns_free_text(content, shown):
    from ecoroute.gateway.anthropic import upstream_error_type

    assert upstream_error_type(content) == shown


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


def _many_objstm_pdf(streams: int, padding: int) -> bytes:
    """A large PDF of `streams` small object streams, each holding one page and followed
    by `padding` incompressible bytes: before the endstream bound, every stream inflated
    from its start to the end of the file."""
    import random
    import zlib

    pad = random.Random(1).randbytes(padding)
    one = (b"<< /Type /ObjStm /N 1 /Filter /FlateDecode >>\nstream\r\n"
           + zlib.compress(b"<< /Type /Page >> ") + b"\r\nendstream\nendobj\n" + pad)  # fmt: skip
    return b"%PDF-1.5\n" + one * streams + b"%EOF\n"


def test_pdf_many_object_streams_in_a_large_body_stay_fast():
    # Bound: 1 s for about 100 MB (the unbounded input took about 2.4 s on the dev machine).
    import time

    from ecoroute.gateway.anthropic import PDF_MAX_OBJSTMS, _pdf_pages

    raw = _many_objstm_pdf(PDF_MAX_OBJSTMS, padding=400_000)  # about 102 MB
    t0 = time.perf_counter()
    pages = _pdf_pages(raw)
    elapsed = time.perf_counter() - t0
    assert pages == PDF_MAX_OBJSTMS  # one page in each stream, all still read
    assert elapsed < 1.0, f"{elapsed:.2f} s"
    # Stream headers with no endstream at all: each reads a bounded window only.
    head = b"<< /Type /ObjStm /Filter /FlateDecode >>\nstream\n"
    raw = b"%PDF-1.5\n" + (head + b"x\x9c" + b"\x00" * 300_000) * 300  # about 90 MB
    t0 = time.perf_counter()
    pages = _pdf_pages(raw)
    elapsed = time.perf_counter() - t0
    assert pages == 0 and elapsed < 1.0, f"{elapsed:.2f} s"


def test_pdf_object_stream_estimates_unchanged_by_the_endstream_bound():
    from ecoroute.gateway.anthropic import PDF_PAGE_TOKENS, _pdf_pages

    for pages, padding in ((1, 0), (10, 800_000), (250, 50_000)):
        assert _pdf_pages(_objstm_pdf(pages, padding)) == pages
    assert request_tokens(_pdf_body(_objstm_pdf(10, 800_000))).total == 10 * PDF_PAGE_TOKENS
    assert _pdf_pages(_many_objstm_pdf(20, padding=1_000)) == 20


def test_block_chars_never_fails_on_a_malformed_document():
    body = {"messages": [{"role": "user", "content": [
        {"type": "document", "source": {"type": "content", "data": 7}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                        "data": "%%%not base64"}},
        {"type": "text", "text": "ok"},
    ]}]}  # fmt: skip
    assert request_tokens(body).total >= 1


# Session cache state (task 6): each model has its own prompt cache, per conversation.
# Test prices copied from tests/test_pricing.py (official page, read 2026-12-29).
CACHED = [
    {"name": "claude-haiku-4-5", "provider": "anthropic", "api_id": "claude-haiku-4-5",
     "clearance": "internal", "anchor": {"model": "b"}, "price_in_per_mtok": 1.00,
     "price_out_per_mtok": 5.00, "price_cache_write_5m_per_mtok": 1.25,
     "price_cache_write_1h_per_mtok": 2.00, "price_cache_read_per_mtok": 0.10},
    {"name": "claude-opus-5-6", "provider": "anthropic", "api_id": "claude-opus-5-6",
     "clearance": "internal", "anchor": {"model": "c"}, "price_in_per_mtok": 4.00,
     "price_out_per_mtok": 20.00, "price_cache_write_5m_per_mtok": 5.00,
     "price_cache_write_1h_per_mtok": 8.00, "price_cache_read_per_mtok": 0.20},
]  # fmt: skip
SESSION_SECRET = "zebra-quartz-session"


class UsageUpstream(Upstream):
    """A fake upstream that reports prompt-cache usage, in JSON or in message_start."""

    def __init__(self, usage=None):
        super().__init__()
        self.usage = usage

    def __call__(self, request):
        body = json.loads(request.content)
        self.calls.append((request.url.path, body, dict(request.headers)))
        usage = {"input_tokens": 5, "output_tokens": 1, **(self.usage or {})}
        msg = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
               "content": [], "usage": usage}  # fmt: skip
        if not body.get("stream"):
            return httpx.Response(200, json=msg)
        start = json.dumps({"type": "message_start", "message": msg}).encode()
        sse = b"event: message_start\r\ndata: " + start + b"\r\n\r\n"
        sse += b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})


def cached_client(upstream, p=(0.1, 0.97)):
    """Opus 5.6 is the only model that qualifies (Haiku 4.5 is predicted to fail), so a
    conversation stays on Opus while Haiku is priced next to it. clock: the fake time."""
    base = ModelMeanPredictor().fit(np.zeros((2, 2)), np.array([p, p]), ["b", "c"])
    eco = EcoRoute(base, "fake", CACHED)
    eco.embed = lambda texts: np.zeros((len(texts), 3), np.float32)
    seen = []
    route = eco.route

    def recording_route(*a, **kw):
        seen.append(route(*a, **kw))
        return seen[-1]

    eco.route = recording_route
    backend = AnthropicBackend(PROVIDERS, env={}, transport=httpx.MockTransport(upstream))
    app = create_app(eco, EchoBackend(), messages_backend=backend, providers=PROVIDERS)
    clock = [1000.0]
    app.state.prompt_cache.clock = lambda: clock[0]
    return TestClient(app), seen, clock


def _turn(n, ttl=None, first="fix the bug " + SESSION_SECRET):
    """Turn n of a conversation with 100,000 cached tokens (400k characters of system
    prompt behind a breakpoint), Claude Code style: a breakpoint on the last block too."""
    mark = {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}
    messages = [{"role": "user", "content": first}]
    for i in range(1, n):
        messages += [{"role": "assistant", "content": f"answer {i}"},
                     {"role": "user", "content": f"next step {i}"}]  # fmt: skip
    last = messages[-1]["content"]
    messages[-1] = {"role": "user",
                    "content": [{"type": "text", "text": last, "cache_control": mark}]}  # fmt: skip
    return {
        "model": "claude-opus-5-6", "max_tokens": 100,
        "system": [{"type": "text", "text": "s" * 400_000, "cache_control": mark}],
        "messages": messages,
    }  # fmt: skip


def _by_name(d):
    return {c.name: c for c in d.candidates}


def _opus_reads(seen):
    return _by_name(seen[-1])["claude-opus-5-6"].warm_reads


def test_session_state_second_turn_reads_the_cache_on_the_same_model_only():
    client, seen, _clock = cached_client(Upstream())
    r1 = client.post("/v1/messages", json=_turn(1))
    r2 = client.post("/v1/messages", json=_turn(2))
    assert r1.status_code == r2.status_code == 200
    d1, d2 = seen
    assert d1.model == d2.model == "claude-opus-5-6"
    # Turn 1: nothing is warm, every model writes the cached prefix.
    assert _by_name(d1)["claude-opus-5-6"].cost.cache_read_usd == 0
    assert "cache assumed cold" in r1.headers["x-ecoroute-reason"]
    # Turn 2 on Opus 5.6: the 100,000 cached tokens (and turn 1's few) are read, about
    # $0.02 (PRODUCT.md).
    opus = _by_name(d2)["claude-opus-5-6"]
    assert 100_000 <= opus.warm_reads <= 100_010
    assert opus.cost.cache_read_usd == pytest.approx(0.02, rel=0.001)
    assert opus.cost.cache_write_usd < 0.0001  # only the few new tokens are written
    # Haiku 4.5 never served this conversation: its cache is cold, the prefix is written.
    haiku = _by_name(d2)["claude-haiku-4-5"]
    assert haiku.warm_reads == 0 and haiku.cost.cache_read_usd == 0
    assert haiku.cost.cache_write_usd == pytest.approx(0.125, rel=0.001)
    # The explanation says which state was assumed, as an estimate.
    reason = r2.headers["x-ecoroute-reason"]
    assert f"cache warm on claude-opus-5-6 (estimated): {opus.warm_reads:,} cache reads" in reason
    assert "Price basis (estimate)" in reason and reason.isascii()
    text = d2.explain()
    assert f"cache warm on claude-opus-5-6 ({opus.warm_reads:,} tokens) (estimated)" in text
    assert "every other model is priced with a cold cache write" in text


def test_session_state_other_conversation_or_key_is_cold():
    client, seen, _clock = cached_client(Upstream())
    one, two = {"x-api-key": "sk-ant-api-one"}, {"x-api-key": "sk-ant-api-two"}
    client.post("/v1/messages", json=_turn(1), headers=one)
    client.post("/v1/messages", json=_turn(2, first="another task entirely"), headers=one)
    client.post("/v1/messages", json=_turn(2), headers=two)
    client.post("/v1/messages", json=_turn(2), headers=one)
    assert [_by_name(d)["claude-opus-5-6"].warm_reads > 0 for d in seen] == [0, 0, 0, 1]
    assert "cache assumed cold" in seen[1].steps[-1]


def test_session_state_expires_after_the_ttl_and_a_hit_refreshes_it():
    client, seen, clock = cached_client(Upstream())

    def warm_after(dt, n):
        clock[0] += dt
        client.post("/v1/messages", json=_turn(n))
        return _opus_reads(seen) > 0

    assert not warm_after(0, 1)
    assert warm_after(299, 2)  # within 5 minutes
    assert warm_after(299, 3)  # the hit at 299 s refreshed the lifetime
    assert not warm_after(301, 4)  # 5 minutes after the last use: expired, cold again
    assert "cache assumed cold" in seen[-1].steps[-1]


def test_session_state_one_hour_breakpoint_lives_one_hour():
    client, seen, clock = cached_client(Upstream())
    client.post("/v1/messages", json=_turn(1, ttl="1h"))
    clock[0] += 3000
    client.post("/v1/messages", json=_turn(2, ttl="1h"))
    assert _opus_reads(seen) >= 100_000
    assert _by_name(seen[-1])["claude-opus-5-6"].tokens.cache_ttl == "1h"
    clock[0] += 3601
    client.post("/v1/messages", json=_turn(3, ttl="1h"))
    assert _opus_reads(seen) == 0


@pytest.mark.parametrize("stream", [False, True])
def test_session_state_billed_usage_updates_the_state(stream):
    # The provider billed 40,000 cached tokens: the next turn reads at most that many.
    up = UsageUpstream({"cache_read_input_tokens": 0, "cache_creation_input_tokens": 40_000})
    client, seen, _clock = cached_client(up)
    r = client.post("/v1/messages", json={**_turn(1), "stream": stream})
    assert r.status_code == 200
    assert (b"message_start" in r.content) == stream
    client.post("/v1/messages", json=_turn(2))
    assert _opus_reads(seen) == 40_000
    # Both usage fields 0: the model cached nothing, so the next turn is cold on it.
    up.usage = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    assert client.post("/v1/messages", json={**_turn(3), "stream": stream}).status_code == 200
    client.post("/v1/messages", json=_turn(4))
    assert _opus_reads(seen) == 0
    assert "cache assumed cold" in seen[-1].steps[-1]


def test_session_state_no_reads_billed_drops_the_prefix_thought_warm():
    # Opus looked warm from turn 1, but the provider billed no reads on turn 2.
    up = UsageUpstream()
    client, seen, _clock = cached_client(up)
    client.post("/v1/messages", json=_turn(1))
    up.usage = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 100_010}
    client.post("/v1/messages", json=_turn(2))
    assert _opus_reads(seen) >= 100_000
    snap = client.app.state.prompt_cache.snapshot()
    (entries,) = (models["claude-opus-5-6"] for models in snap.values())
    # Turn 1's entries (its system and last block) are gone; turn 2's own writes remain.
    assert [billed for _e, _t, billed in entries.values()] == [100_010, 100_010]
    client.post("/v1/messages", json=_turn(3))
    assert 100_000 <= _opus_reads(seen) <= 100_010


def test_session_state_holds_only_hashes_no_text_or_key(caplog):
    caplog.set_level("DEBUG")
    client, _seen, _clock = cached_client(Upstream())
    key = "sk-ant-api03-" + "k" * 40
    for n in (1, 2, 3):
        client.post("/v1/messages", json=_turn(n), headers={"x-api-key": key})
    state = client.app.state.prompt_cache
    snap = state.snapshot()
    assert len(snap) == 1
    names, blobs = set(), []
    for conv, models in snap.items():
        blobs.append(conv)
        for model, entries in models.items():
            names.add(model)
            for prefix, (expires, ttl, billed) in entries.items():
                blobs.append(prefix)
                assert isinstance(expires, float) and ttl in ("5m", "1h")
                assert billed is None or isinstance(billed, int)
    assert names == {"claude-opus-5-6"}
    assert all(isinstance(b, bytes) and len(b) == 16 for b in blobs)
    dump = repr(snap) + repr(vars(state))
    for text in (SESSION_SECRET, "fix the bug", "next step", "sss", key, "kkkk"):
        assert text not in dump
        assert text.encode() not in b"".join(blobs)
        assert text not in caplog.text


def test_session_state_memory_is_bounded():
    from ecoroute.gateway.sessions import CacheState, Prefixes

    state = CacheState(clock=lambda: 0.0, max_conversations=5, max_prefixes=3)
    for i in range(50):
        p = Prefixes(((state.key(b"%d" % i), 10),), ((0, "5m"),))
        state.record(state.key(b"conv%d" % i), "m", p, None, 0.0)
    assert len(state) == 5
    conv = state.key(b"one")
    for i in range(20):
        p = Prefixes(((state.key(b"p%d" % i), 10 * i),), ((0, "5m"),))
        state.record(conv, "m", p, None, 0.0)
    assert len(state.snapshot()[conv]["m"]) == 3
    assert len(state) == 5  # the newest conversation pushed out the oldest


def test_session_state_tap_reads_usage_split_across_chunks():
    import asyncio

    from ecoroute.gateway.anthropic import tap_usage

    usage = {"cache_read_input_tokens": 7, "cache_creation_input_tokens": 3}
    start = json.dumps({"type": "message_start", "message": {"usage": usage}}).encode()
    sse = b"event: message_start\ndata: " + start + b"\n\nevent: ping\ndata: {}\n\n"
    chunks = [sse[i : i + 9] for i in range(0, len(sse), 9)]
    got = []

    async def source():
        for c in chunks:
            yield c

    async def run():
        return [c async for c in tap_usage(source(), got.append)]

    assert b"".join(asyncio.run(run())) == sse  # passed through unchanged
    assert got == [usage]


def test_session_state_never_lets_a_warm_model_skip_clearance():
    from ecoroute.confidentiality import Classification, Level
    from ecoroute.routing import Router
    from ecoroute.routing.pricing import RequestTokens

    catalog = [{**CACHED[0], "clearance": "restricted"}, {**CACHED[1], "clearance": "public"}]
    d = Router(catalog).decide(
        "q", {"claude-haiku-4-5": 0.1, "claude-opus-5-6": 0.99},
        tokens=RequestTokens(10, cache_write=100_000),
        classification=Classification(Level.CONFIDENTIAL, []),
        warm={"claude-opus-5-6": 100_000},
    )  # fmt: skip
    assert d.model == "claude-haiku-4-5"
    assert not _by_name(d)["claude-opus-5-6"].allowed


# Lookback positions (prompt-caching docs, read 2026-12-29): "a run of consecutive
# `tool_use` blocks counts as one position, and so does a run of consecutive
# `tool_result` blocks".
EPH = {"type": "ephemeral"}


def _warm_after(body1, body2):
    """What CacheState thinks is warm for body2 right after body1 was served."""
    from ecoroute.gateway.anthropic import cache_prefixes
    from ecoroute.gateway.sessions import CacheState

    state = CacheState(clock=lambda: 0.0)
    conv = state.key(b"conversation")
    state.record(conv, "m", cache_prefixes(body1, state), None, 0.0)
    return state.warm(conv, cache_prefixes(body2, state))


def _uncached(body):
    """A copy of a request without cache_control in its messages (it moves each turn)."""
    out = json.loads(json.dumps(body))
    for msg in out["messages"]:
        for b in msg["content"] if isinstance(msg["content"], list) else []:
            b.pop("cache_control", None)
            for inner in b.get("content") if isinstance(b.get("content"), list) else []:
                inner.pop("cache_control", None)
    return out


def _first_turn():
    """System (1,000 tokens) and a 100,000-token user block, a breakpoint on each."""
    return {
        "model": "claude-opus-5-6", "max_tokens": 100,
        "system": [{"type": "text", "text": "s" * 4_000, "cache_control": EPH}],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "u" * 400_000, "cache_control": EPH}]}],
    }  # fmt: skip


def _with_tool_round(body, n, text=False, inner=1):
    """body plus an assistant turn with n parallel tool calls (a text block first when
    text) and a user turn with their n results (inner content blocks each)."""
    out = _uncached(body)
    calls = [{"type": "text", "text": "let me look"}] if text else []
    k = len(out["messages"])
    calls += [{"type": "tool_use", "id": f"t{k}_{i}", "name": "Read", "input": {"path": f"f{i}"}}
              for i in range(n)]  # fmt: skip
    results = [{"type": "tool_result", "tool_use_id": f"t{k}_{i}",
                "content": [{"type": "text", "text": f"line {i} {j}"} for j in range(inner)]}
               for i in range(n)]  # fmt: skip
    out["messages"] += [{"role": "assistant", "content": calls},
                        {"role": "user", "content": results}]  # fmt: skip
    return out


def _mark_last(body):
    body["messages"][-1]["content"][-1]["cache_control"] = EPH
    return body


def test_session_state_parallel_tool_calls_count_as_one_position_each_run():
    # 12 tool_use + 12 tool_result blocks (24 inner blocks too): 2 positions, not 36.
    one = _first_turn()
    two = _mark_last(_with_tool_round(one, 12, inner=2))
    assert 101_000 <= _warm_after(one, two)["m"] <= 101_010  # system + the user block


def test_session_state_parallel_tool_calls_keep_the_warm_model_cheap():
    # Same scenario through the gateway: Opus 5.6 reads about 101,000 tokens (~$0.02)
    # instead of writing them again (~$0.50).
    client, seen, _clock = cached_client(Upstream())
    one = _first_turn()
    client.post("/v1/messages", json=one)
    client.post("/v1/messages", json=_mark_last(_with_tool_round(one, 12)))
    opus = _by_name(seen[-1])["claude-opus-5-6"]
    assert 101_000 <= opus.warm_reads <= 101_010
    assert opus.cost.cache_read_usd == pytest.approx(0.0202, rel=0.001)
    assert opus.cost.cache_write_usd < 0.01  # only the tool round is written


def test_session_state_mixed_text_and_tool_use_rounds_count_positions():
    # Each round: a text block, a run of 3 tool_use, a run of 3 tool_result (6 inner
    # blocks): 3 positions over 13 blocks. 6 rounds = 18 positions behind the turn-1
    # entry (78 blocks): that entry is the 19th position, in the window.
    one = _first_turn()
    body = one
    for _ in range(6):
        body = _with_tool_round(body, 3, text=True, inner=2)
    assert _warm_after(one, _mark_last(body))["m"] >= 101_000
    # 7 rounds = 21 positions: the turn-1 entry is the 22nd, outside the window; only
    # the system prompt's own breakpoint still finds its entry.
    body = _with_tool_round(body, 3, text=True, inner=2)
    assert _warm_after(one, _mark_last(body)) == {"m": 1_000}


def test_session_state_more_than_20_positions_behind_is_cold():
    one = _first_turn()
    body = _uncached(one)
    for i in range(10):  # 20 text blocks after the turn-1 breakpoint
        body["messages"] += [
            {"role": "assistant", "content": [{"type": "text", "text": f"a{i}"}]},
            {"role": "user", "content": [{"type": "text", "text": f"u{i}"}]},
        ]
    # The breakpoint is the 1st position, the turn-1 entry the 21st: outside the window.
    assert _warm_after(one, _mark_last(json.loads(json.dumps(body)))) == {"m": 1_000}
    # One block fewer: the turn-1 entry is the 20th position, a hit.
    body["messages"] = body["messages"][:-1]
    assert _warm_after(one, _mark_last(body))["m"] >= 101_000


def test_session_state_5m_hit_does_not_count_when_a_later_1h_breakpoint_misses():
    # Docs (Mixing different TTLs): "A hit on an entry cached with a 5-minute TTL doesn't
    # count if a 1-hour cache_control block after it is a cache miss." Turn 2's last 1h
    # breakpoint is new (a miss), so the 5m entries of turn 1 before it are not read: the
    # whole prefix is a 1h write, about 100,000 tokens at $8/MTok.
    client, seen, clock = cached_client(Upstream())
    client.post("/v1/messages", json=_turn(1))  # 5m entries at t=1000
    clock[0] += 200
    client.post("/v1/messages", json=_turn(2, ttl="1h"))
    opus = _by_name(seen[-1])["claude-opus-5-6"]
    assert opus.warm_reads == 0
    assert opus.cost.cache_read_usd == 0
    assert opus.cost.cache_write_usd == pytest.approx(0.80, rel=0.01)
    snap = client.app.state.prompt_cache.snapshot()
    (entries,) = (models["claude-opus-5-6"] for models in snap.values())
    # Not read, so not refreshed: turn 1's last 5m entry still ends at t=1300. The system
    # prompt's prefix is written again as 1h (from t=1200), and so is turn 2's last block.
    assert [v[:2] for v in sorted(entries.values())] == [
        (1300.0, "5m"), (4800.0, "1h"), (4800.0, "1h"),
    ]  # fmt: skip


def test_session_state_one_hour_breakpoint_reading_a_5m_entry_keeps_5_minutes():
    # Docs: "A request that reads an entry cached with a 5-minute TTL restarts its
    # 5-minute lifetime, even if the request now sets "ttl": "1h"." Every 1h breakpoint
    # here is itself a hit (the same request again), so the 5m hits count.
    client, seen, clock = cached_client(Upstream())
    client.post("/v1/messages", json=_turn(1))  # 5m entries at t=1000
    clock[0] += 200
    client.post("/v1/messages", json=_turn(1, ttl="1h"))  # reads them with ttl 1h
    assert _opus_reads(seen) >= 100_000
    snap = client.app.state.prompt_cache.snapshot()
    (entries,) = (models["claude-opus-5-6"] for models in snap.values())
    # The two entries read stay 5m, restarted at t=1200.
    assert [v[:2] for v in sorted(entries.values())] == [(1500.0, "5m"), (1500.0, "5m")]
    clock[0] += 301
    client.post("/v1/messages", json=_turn(1, ttl="1h"))  # expired
    assert _opus_reads(seen) == 0


@pytest.mark.parametrize(
    ("change", "left"),
    [
        ({"thinking": {"type": "enabled", "budget_tokens": 2048}}, 0),  # treated as all
        ({"output_config": {"effort": "low"}}, 0),  # treated as all
        ({"speed": "fast"}, 0),  # system and messages (tools: none here)
        ({"tool_choice": {"type": "any"}}, 1_000),  # messages only
        ("image", 1_000),  # messages only
    ],
)
def test_session_state_settings_that_invalidate_the_cache_make_it_cold(change, left):
    one = _first_turn()
    two = _mark_last(_with_tool_round(one, 1))
    assert _warm_after(one, two)["m"] >= 101_000  # same settings: warm
    if change == "image":
        img = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                           "data": "iVBORw0KGgo="}}  # fmt: skip
        two["messages"][-1]["content"].append(img)  # after the breakpoint
        changed = two
    else:
        changed = {**two, **change}
    assert _warm_after(one, changed).get("m", 0) == left


def test_session_state_tools_change_invalidates_everything_speed_keeps_tools():
    tools = [{"name": "Read", "description": "d" * 4_000, "input_schema": {"type": "object"},
              "cache_control": EPH}]  # fmt: skip
    one = {**_first_turn(), "tools": tools}
    two = _mark_last(_with_tool_round(one, 1))
    assert _warm_after(one, two)["m"] >= 102_000
    other = [{**tools[0], "description": "e" * 4_000}]
    assert _warm_after(one, {**two, "tools": other}) == {}
    fast = _warm_after(one, {**two, "speed": "fast"})["m"]
    assert 1_000 < fast < 1_100  # only the tools' entry


def test_session_state_thinking_budget_change_is_cold_display_change_is_not():
    one = {**_first_turn(), "thinking": {"type": "enabled", "budget_tokens": 2048}}
    two = _mark_last(_with_tool_round(one, 1))
    assert _warm_after(one, {**two, "thinking": {"type": "enabled", "budget_tokens": 4096}}) == {}
    shown = {"type": "enabled", "budget_tokens": 2048, "display": "omitted"}
    assert _warm_after(one, {**two, "thinking": shown})["m"] >= 101_000
    assert _warm_after(one, {**two, "max_tokens": 999})["m"] >= 101_000  # not an invalidator


def test_session_state_retry_without_optional_settings_records_what_was_sent():
    # Opus refuses thinking; the retry without optional settings answers. The state must
    # hold that payload's prefixes, not the refused request's.
    up = Upstream(refuse={"claude-opus-5-6": lambda body, h: "thinking" in body})
    client, seen, clock = cached_client(up)
    # ecoroute/auto asks for no catalog model, so the only retry is without optional
    # settings (an unknown model would be passed through unrouted, task 8).
    think = {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    turn1 = {**_turn(1), "model": "ecoroute/auto", **think}
    r = client.post("/v1/messages", json=turn1)
    assert r.status_code == 200 and "thinking" not in up.calls[-1][1]
    clock[0] += 10
    client.post("/v1/messages", json={**_turn(2), "model": "ecoroute/auto"})
    assert _opus_reads(seen) >= 100_000  # what was sent is warm
    clock[0] += 10
    client.post("/v1/messages", json={**_turn(2), "model": "ecoroute/auto", **think})
    assert _opus_reads(seen) == 0  # with thinking, it was never sent: priced cold


@pytest.mark.parametrize(
    ("api_id", "strips"),
    [
        ("claude-haiku-4-5", True), ("claude-haiku-4-5-20251001", True),
        ("claude-sonnet-4-5", True), ("claude-opus-4-1", True),
        ("claude-opus-4-20250514", True), ("claude-sonnet-4-20250514", True),
        ("claude-haiku-5-5", False), ("claude-opus-4-5-20251101", False),
        ("claude-sonnet-4-6", False), ("claude-opus-5-6", False), ("claude-sonnet-5", False),
        ("claude-mythos-preview", False), ("claude-fable-5-2", False),
        ("claude-haiku-6", True), ("gemini-3.8-flash", True), ("", True),  # not named: cold
    ],
)  # fmt: skip
def test_strips_thinking_follows_the_models_named_in_the_docs(api_id, strips):
    from ecoroute.gateway.anthropic import strips_thinking

    assert strips_thinking({"name": "x", "api_id": api_id}) is strips


THINK = {"thinking": {"type": "enabled", "budget_tokens": 2048}}


def _thinking_tool_loop():
    """A 1,000-token system prompt, a short question, a thinking block and a tool call,
    then a 100,000-token tool result behind a breakpoint."""
    return {
        "model": "claude-opus-5-6", "max_tokens": 100, **THINK,
        "system": [{"type": "text", "text": "s" * 4_000, "cache_control": EPH}],
        "messages": [
            {"role": "user", "content": "what is in the file?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "let me read it", "signature": "sig1"},
                {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "f"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "r" * 400_000,
                 "cache_control": EPH}]},
        ],
    }  # fmt: skip


def _next(body, user_block):
    out = _uncached(body)
    out["messages"] += [
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "now answer", "signature": "sig2"},
            {"type": "tool_use", "id": "t2", "name": "Read", "input": {"path": "g"}}]
         if user_block["type"] == "tool_result" else [
            {"type": "thinking", "thinking": "now answer", "signature": "sig2"},
            {"type": "text", "text": "it holds r"}]},
        {"role": "user", "content": [{**user_block, "cache_control": EPH}]},
    ]  # fmt: skip
    return out


def _served_by(model, p):
    """A client where model serves the conversation (p: predicted success of Haiku 4.5,
    Opus 5.6)."""
    client, seen, clock = cached_client(Upstream(), p=p)
    client.post("/v1/messages", json=_thinking_tool_loop())
    assert seen[-1].model == model
    clock[0] += 10
    return client, seen


def test_session_state_text_turn_after_thinking_is_cold_on_a_model_that_strips_it():
    # Docs: "On other models, all previously cached thinking blocks are stripped from
    # context, and any messages that follow those thinking blocks are removed from the
    # cache" -- "the cache misses from the first of them". Haiku 4.5 strips: only the
    # system prompt (before the first thinking block) is still warm.
    client, seen = _served_by("claude-haiku-4-5", (0.97, 0.97))
    text = {"type": "text", "text": "thanks, now fix it"}
    client.post("/v1/messages", json=_next(_thinking_tool_loop(), text))
    haiku = _by_name(seen[-1])["claude-haiku-4-5"]
    assert 0 < haiku.warm_reads <= 1_010
    assert haiku.cost.cache_write_usd > 0.12  # the 100,000-token tool result is rewritten


def test_session_state_tool_loop_with_thinking_stays_warm_on_a_model_that_strips():
    # "Cache remains valid when only tool results are provided as user messages."
    client, seen = _served_by("claude-haiku-4-5", (0.97, 0.97))
    result = {"type": "tool_result", "tool_use_id": "t2", "content": "ok"}
    client.post("/v1/messages", json=_next(_thinking_tool_loop(), result))
    assert _by_name(seen[-1])["claude-haiku-4-5"].warm_reads >= 101_000


def test_session_state_text_turn_after_thinking_stays_warm_on_a_model_that_keeps_it():
    # "On Claude Opus 4.5 and later Opus models [...] thinking blocks are preserved by
    # default, so the cache remains valid".
    client, seen = _served_by("claude-opus-5-6", (0.1, 0.97))
    text = {"type": "text", "text": "thanks, now fix it"}
    client.post("/v1/messages", json=_next(_thinking_tool_loop(), text))
    assert _opus_reads(seen) >= 101_000


def test_session_state_citations_toggle_invalidates_system_and_messages_not_tools():
    # Docs: "Citations toggle | ✓ | ✘ | ✘ | Enabling/disabling citations modifies the
    # system prompt".
    tools = [{"name": "Read", "description": "d" * 4_000, "input_schema": {"type": "object"},
              "cache_control": EPH}]  # fmt: skip
    one = {**_first_turn(), "tools": tools}
    two = _mark_last(_with_tool_round(one, 1))
    doc = {"type": "document", "source": {"type": "text", "media_type": "text/plain",
                                          "data": "the source"}}  # fmt: skip
    two["messages"][-1]["content"].append(doc)  # after the breakpoint
    assert _warm_after(one, two)["m"] >= 102_000  # a document without citations: warm
    two["messages"][-1]["content"][-1] = {**doc, "citations": {"enabled": True}}
    on = _warm_after(one, two)["m"]
    assert 1_000 < on < 1_100  # only the tools' entry
    # Turned off again after a request with citations on: cold again from the system.
    three = json.loads(json.dumps(two))
    three["messages"][-1]["content"][-1]["citations"] = {"enabled": False}
    assert 1_000 < _warm_after(two, three)["m"] < 1_100


def test_session_state_tap_applies_the_cumulative_message_delta_usage():
    import asyncio

    from ecoroute.gateway.anthropic import tap_usage

    start = {"input_tokens": 5, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0, "output_tokens": 1}  # fmt: skip
    final = {"input_tokens": 5, "cache_read_input_tokens": 90_000,
             "cache_creation_input_tokens": 1_200, "output_tokens": 50}  # fmt: skip
    big = {"type": "content_block_delta", "delta": {"type": "text_delta",
                                                    "text": "message_start" * 9000}}  # fmt: skip
    events = [
        ("message_start", {"type": "message_start", "message": {"usage": start}}),
        ("content_block_delta", big),  # larger than the scan limit: skipped
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                           "usage": {"output_tokens": 20}}),
        ("message_delta", {"type": "message_delta", "delta": {}, "usage": final}),
        ("message_stop", {"type": "message_stop"}),
    ]  # fmt: skip
    sse = b"".join(
        b"event: " + n.encode() + b"\r\ndata: " + json.dumps(d).encode() + b"\r\n\r\n"
        for n, d in events
    )
    chunks = [sse[i : i + 7] for i in range(0, len(sse), 7)]
    got = []

    async def source():
        for c in chunks:
            yield c

    async def run():
        return [c async for c in tap_usage(source(), got.append)]

    assert b"".join(asyncio.run(run())) == sse  # passed through unchanged
    assert got == [final]  # reported once, with the final cumulative counts


class DeltaUpstream(UsageUpstream):
    """A streaming upstream whose final message_delta carries other cache counts."""

    def __init__(self, usage, delta_usage):
        super().__init__(usage)
        self.delta_usage = delta_usage

    def __call__(self, request):
        r = super().__call__(request)
        if not json.loads(request.content).get("stream"):
            return r
        delta = {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                 "usage": self.delta_usage}  # fmt: skip
        sse = r.content.replace(
            b"event: message_stop",
            b"event: message_delta\ndata: "
            + json.dumps(delta).encode()
            + b"\n\nevent: message_stop",
        )
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})


def test_session_state_streamed_message_delta_usage_updates_the_state():
    # message_start says nothing was cached; the final message_delta bills 30,000 cache
    # writes: the state follows the final values.
    up = DeltaUpstream(
        {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 30_000, "output_tokens": 3},
    )
    client, seen, _clock = cached_client(up)
    r = client.post("/v1/messages", json={**_turn(1), "stream": True})
    assert r.status_code == 200 and b"message_delta" in r.content
    client.post("/v1/messages", json=_turn(2))
    assert _opus_reads(seen) == 30_000  # message_start alone said 0 and 0: cold


# Known and unknown models (task 8), against the real configs/models.yaml.
REAL_PROVIDERS = {"anthropic": PROVIDERS["anthropic"]}
FABLE = "claude-fable-5-2"


def _real_messages_catalog():
    path = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"
    models = yaml.safe_load(path.read_text(encoding="utf-8"))["models"]
    return [m for m in models if m["provider"] == "anthropic"]


def real_client(upstream, caller_keys_only=False):
    catalog = _real_messages_catalog()
    anchors = sorted({m["anchor"]["model"] for m in catalog})
    base = ModelMeanPredictor().fit(np.zeros((2, 3)), np.full((2, len(anchors)), 0.99), anchors)
    eco = EcoRoute(base, "fake", catalog)
    eco.embed = lambda texts: np.zeros((len(texts), 3), np.float32)
    backend = AnthropicBackend(
        REAL_PROVIDERS, env={"ANTHROPIC_KEY": "server-key"}, caller_keys_only=caller_keys_only,
        transport=httpx.MockTransport(upstream),
    )  # fmt: skip
    app = create_app(eco, EchoBackend(), messages_backend=backend, providers=REAL_PROVIDERS)
    return TestClient(app)


@pytest.mark.parametrize(
    ("requested", "entry"),
    [
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        ("claude-haiku-4-5", "claude-haiku-4-5"),
        ("claude-haiku-5-5-20261001", "claude-haiku-5-5"),
        ("claude-opus-5-5", "claude-opus-5-5"),
        ("claude-opus-5-5-20261101", "claude-opus-5-5"),
        ("claude-sonnet-5-5-20261101", "claude-sonnet-5-5"),
        ("claude-sonnet-5-6", "claude-sonnet-5-6"),
    ],
)
def test_match_requested_real_catalog_keeps_the_version_asked_for(requested, entry):
    assert match_requested(requested, _real_messages_catalog())["name"] == entry


@pytest.mark.parametrize("requested", [FABLE, "claude-sonnet-4-6", "claude-haiku-4", "opus"])
def test_match_requested_real_catalog_unknown_version_is_none(requested):
    assert match_requested(requested, _real_messages_catalog()) is None


def test_match_requested_longest_prefix_wins():
    pool = [{"name": "m-1", "api_id": "m-1"}, {"name": "m-1-5", "api_id": None}]
    assert match_requested("m-1-5-2026", pool)["name"] == "m-1-5"
    assert match_requested("m-1-2026", pool)["name"] == "m-1"
    assert match_requested("m-10", pool) is None


@pytest.mark.parametrize(
    ("requested", "api_id"),
    [
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        ("claude-opus-5-5-20261101", "claude-opus-5-5"),
        ("claude-sonnet-5-5-20261101", "claude-sonnet-5-5"),
    ],
)
def test_known_dated_id_stays_on_its_own_entry_messages_and_count_tokens(requested, api_id):
    # Every other model refuses the request, so the gateway falls back to the one asked
    # for: that must be the requested version, not a newer one of the same family.
    others = [m["api_id"] for m in _real_messages_catalog() if m["api_id"] != api_id]
    up = Upstream(refuse={a: (lambda b, h: True) for a in others})
    client = real_client(up)
    r = send(client, "hi", model=requested)
    assert r.status_code == 200 and up.calls[-1][1]["model"] == api_id
    assert {c[1]["model"] for c in up.calls} <= {api_id, *others}
    up.calls.clear()
    body = {"model": requested, "messages": [{"role": "user", "content": "hi"}]}
    r = client.post("/v1/messages/count_tokens", json=body)
    assert r.status_code == 200 and [c[1]["model"] for c in up.calls] == [api_id]


def test_known_model_routing_is_unchanged():
    up = Upstream()
    r = send(real_client(up), "hi", model="claude-opus-5-5")
    assert r.status_code == 200 and len(up.calls) == 1
    assert up.calls[0][1]["model"] == r.headers["x-ecoroute-model"] == "claude-haiku-5-5"
    assert "passed through" not in r.headers["x-ecoroute-reason"]


@pytest.mark.parametrize("level", [None, "public", "internal"])
@pytest.mark.parametrize("stream", [False, True])
def test_unknown_model_passes_through_unchanged(level, stream):
    up = Upstream()
    headers = {"x-ecoroute-min-level": level} if level else {}
    body = {"model": FABLE, "max_tokens": 100, "temperature": 0.3, "stream": stream,
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "messages": [{"role": "user", "content": "write a fable about a fox"}]}  # fmt: skip
    r = real_client(up).post("/v1/messages", json=body, headers=headers)
    assert r.status_code == 200
    assert len(up.calls) == 1 and up.calls[0][0] == "/v1/messages"
    assert up.calls[0][1] == body  # same model ID, same body, no routing
    assert r.headers["x-ecoroute-model"] == FABLE
    assert r.headers["x-ecoroute-reason"] == (
        f"passed through unrouted: {FABLE} is not in the catalog, sent unchanged; no price known"
    )
    assert "$" not in r.headers["x-ecoroute-reason"]


@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "some-other-model"])
def test_unknown_model_any_id_passes_through_as_itself(model):
    up = Upstream()
    r = send(real_client(up), "hi", model=model)
    assert r.status_code == 200 and up.calls[0][1]["model"] == model


def test_unknown_model_count_tokens_passes_through_unchanged():
    up = Upstream()
    body = {"model": FABLE, "messages": [{"role": "user", "content": "hi"}]}
    r = real_client(up).post("/v1/messages/count_tokens", json=body)
    assert r.json() == {"input_tokens": 7}
    assert up.calls[0][0] == "/v1/messages/count_tokens" and up.calls[0][1] == body
    assert r.headers["x-ecoroute-model"] == FABLE


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
@pytest.mark.parametrize(
    ("level", "text"),
    [("confidential", "merger plan zebra-quartz"), ("restricted", f"deploy key {AWS}")],
)
def test_unknown_model_confidential_content_is_refused(path, level, text, caplog):
    up = Upstream()
    body = {"model": FABLE, "max_tokens": 100, "messages": [{"role": "user", "content": text}]}
    with caplog.at_level("DEBUG"):
        r = real_client(up).post(path, json=body, headers={"x-ecoroute-min-level": level})
    assert r.status_code == 403 and up.calls == []
    err = r.json()
    assert err["type"] == "error" and FABLE in err["error"]["message"]
    assert level in err["error"]["message"]
    for secret in (text, "zebra-quartz", AWS):
        assert secret not in r.text and secret not in caplog.text


def test_unknown_model_secret_found_in_text_is_refused_not_redacted(caplog):
    up = Upstream()
    with caplog.at_level("DEBUG"):
        r = send(real_client(up), f"my key is {AWS}", model=FABLE)
    assert r.status_code == 403 and up.calls == [] and FABLE in r.text
    assert AWS not in r.text and AWS not in caplog.text


def test_unknown_model_hosted_still_refuses_oauth_and_no_key_first():
    up = Upstream()
    client = real_client(up, caller_keys_only=True)
    body = {"model": FABLE, "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
    for path in ("/v1/messages", "/v1/messages/count_tokens"):
        r = client.post(path, json=body, headers={"authorization": "Bearer sk-ant-oat01-x"})
        assert r.status_code == 401 and "authentication_error" in r.text
        assert client.post(path, json=body).status_code == 401
    assert up.calls == []
    r = client.post("/v1/messages", json=body, headers={"x-api-key": "caller-key"})
    assert r.status_code == 200 and up.calls[0][1]["model"] == FABLE
    assert up.calls[0][2]["x-api-key"] == "caller-key"


def test_auto_model_is_still_routed():
    up = Upstream()
    r = send(real_client(up), "hi", model="ecoroute/auto")
    assert r.status_code == 200 and up.calls[0][1]["model"] == "claude-haiku-5-5"


def test_passthrough_model_never_picks_an_entry_below_the_unknown_model_clearance():
    from ecoroute.gateway.anthropic import passthrough_model

    pool = [
        {"name": "fable-public", "api_id": "claude-fable-5-1", "provider": "open",
         "clearance": "public"},
        {"name": "other", "api_id": "x-1", "provider": "anthropic", "clearance": "internal"},
    ]  # fmt: skip
    # The public entry shares the longest start with the ID, but is not cleared.
    assert passthrough_model(FABLE, pool)["provider"] == "anthropic"
    assert passthrough_model(FABLE, pool)["api_id"] == FABLE
    assert passthrough_model(FABLE, pool[:1]) is None
    assert passthrough_model(FABLE, [{**pool[0], "clearance": "restricted"}])["provider"] == "open"


def test_passthrough_refused_when_no_provider_is_cleared_for_unknown_models(caplog):
    catalog = [{**m, "clearance": "public"} for m in _real_messages_catalog()]
    anchors = sorted({m["anchor"]["model"] for m in catalog})
    base = ModelMeanPredictor().fit(np.zeros((2, 3)), np.full((2, len(anchors)), 0.99), anchors)
    eco = EcoRoute(base, "fake", catalog)
    eco.embed = lambda texts: np.zeros((len(texts), 3), np.float32)
    up = Upstream()
    backend = AnthropicBackend(
        REAL_PROVIDERS, env={"ANTHROPIC_KEY": "k"}, transport=httpx.MockTransport(up)
    )
    client = TestClient(
        create_app(eco, EchoBackend(), messages_backend=backend, providers=REAL_PROVIDERS)
    )
    with caplog.at_level("DEBUG"):
        r = send(client, "write a fable about a fox", model=FABLE)
    assert r.status_code == 403 and up.calls == [] and FABLE in r.text
    assert "no provider here is cleared" in r.text
    assert "fable about a fox" not in r.text and "fable about a fox" not in caplog.text


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_passthrough_padded_model_id_gets_a_stripped_header(path):
    up = Upstream()
    padded = f"  {FABLE} "
    body = {"model": padded, "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
    r = real_client(up).post(path, json=body)
    assert r.status_code == 200
    assert r.headers["x-ecoroute-model"] == FABLE
    assert up.calls[0][1]["model"] == padded  # sent unchanged


def test_unknown_model_count_tokens_sonnet_4_6_goes_upstream_unchanged():
    up = Upstream()
    body = {"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}]}
    r = real_client(up).post("/v1/messages/count_tokens", json=body)
    assert r.status_code == 200 and r.json() == {"input_tokens": 7}
    assert [c[1]["model"] for c in up.calls] == ["claude-sonnet-4-6"]
    assert up.calls[0][0] == "/v1/messages/count_tokens"
    assert r.headers["x-ecoroute-model"] == "claude-sonnet-4-6"
