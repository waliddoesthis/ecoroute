"""The switching rule (Milestone 1, task 7): a conversation warm on one model moves only
when the expected saving beats the cost of moving, the likely return included.

Prices come from configs/models.yaml (official page, checked 2026-12-29). No paid API is
called: the upstream is a fake transport.
"""

import copy
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from ecoroute.confidentiality import Classification, Level
from ecoroute.gateway import AnthropicBackend, EchoBackend, create_app
from ecoroute.gateway.sessions import CacheState
from ecoroute.predictors import ModelMeanPredictor
from ecoroute.routing import Router
from ecoroute.routing.decision import (
    SWITCH_HISTORY_TURNS,
    SWITCH_HORIZON_TURNS,
    SWITCH_MARGIN,
    SWITCH_OUT_TOKENS,
)
from ecoroute.routing.pricing import RequestTokens
from ecoroute.service import EcoRoute

ROOT = Path(__file__).resolve().parents[1]
MODELS = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"]
PROVIDERS = yaml.safe_load((ROOT / "configs/providers.yaml").read_text())["providers"]
OPUS, HAIKU45, HAIKU55 = "claude-opus-5-6", "claude-haiku-4-5", "claude-haiku-5-5"
SECRET = "walrus-cobalt-switch"  # must never show up in any state or header


def p_easy(names):
    return {n: 0.9 for n in names}


def p_hard(names):
    # Only the two Opus models clear the balanced floor (tau 0.70).
    return {n: (0.9 if n == OPUS else 0.85 if n == "claude-opus-5-5" else 0.5) for n in names}


class Upstream:
    def __init__(self):
        self.models = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.models.append(body["model"])
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 5, "output_tokens": 1},
        })  # fmt: skip


def real_client(models=MODELS):
    """The gateway over the real catalog and providers; the quality score says hard when
    the human's prompt contains HARD (a stand-in for the trained predictor)."""
    anchors = sorted({m["anchor"]["model"] for m in models if m.get("enabled", True)})
    base = ModelMeanPredictor().fit(np.zeros((2, 1)), np.full((2, len(anchors)), 0.9), anchors)
    eco = EcoRoute(base, "fake", copy.deepcopy(models))
    names = [m["name"] for m in eco.catalog]
    eco.embed = lambda texts: np.array([[1.0 if "HARD" in t else 0.0] for t in texts], np.float32)
    eco.predictor.predict_one = lambda x: p_hard(names) if x[0] > 0 else p_easy(names)
    seen = []
    route = eco.route

    def recording_route(*a, **kw):
        seen.append(route(*a, **kw))
        return seen[-1]

    eco.route = recording_route
    up = Upstream()
    backend = AnthropicBackend(PROVIDERS, env={}, transport=httpx.MockTransport(up))
    app = create_app(eco, EchoBackend(), messages_backend=backend, providers=PROVIDERS)
    clock = [1000.0]
    app.state.prompt_cache.clock = lambda: clock[0]
    return TestClient(app), seen, clock, up


EPH = {"type": "ephemeral"}


def prompt(t):
    return f"step {t}: " + ("HARD redesign the scheduler" if t % 2 == 0 else "rename a variable")


def session_body(n, ask=prompt):
    """Request n of a Claude Code style session: a 20,000-token system prompt (80,000
    characters) behind a breakpoint, then per turn a tool run (tool_use, an 8,000-character
    tool_result) and the human's next prompt, ask(t), with the breakpoint on the last
    block. The first user message (part of the conversation's identity) never changes."""
    messages = [{"role": "user", "content": [{"type": "text", "text": f"{SECRET} {prompt(1)}"}]}]
    for t in range(2, n + 1):
        messages += [
            {"role": "assistant", "content": [
                {"type": "text", "text": f"reading {t}"},
                {"type": "tool_use", "id": f"t{t}", "name": "Read", "input": {"path": f"{t}.py"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{t}", "content": f"{t} " + "x" * 8000},
                {"type": "text", "text": ask(t)},
            ]},
        ]  # fmt: skip
    messages[-1]["content"][-1]["cache_control"] = EPH
    return {
        "model": OPUS, "max_tokens": 32000,
        "system": [{"type": "text", "text": "s" * 80_000, "cache_control": EPH}],
        "messages": messages,
    }  # fmt: skip


def test_switch_50_turn_session_alternating_easy_hard_switches_at_most_once():
    client, seen, clock, up = real_client()
    served, reasons = [], []
    for n in range(1, 51):
        # 60 s between requests (inside the 5-minute TTL), and one 400 s pause before
        # turn 26 (hard): every cache expires, the choice is free again.
        clock[0] += 400 if n == 26 else 60
        r = client.post("/v1/messages", json=session_body(n))
        assert r.status_code == 200
        served.append(r.headers["x-ecoroute-model"])
        reasons.append(r.headers["x-ecoroute-reason"])
    assert served == up.models
    switches = [n for n in range(2, 51) if served[n - 1] != served[n - 2]]
    # Turn 1 (easy, nothing warm): the cheapest model. Turn 2 (hard): Haiku 5.5 does not
    # meet the quality bar, so it moves to Opus 5.6. Every easy turn after stays there.
    assert served[0] == HAIKU55
    assert switches == [2]
    assert set(served[1:]) == {OPUS}
    assert "it does not meet the quality bar" in reasons[1]
    # The context grew from about 20,000 to over 100,000 tokens (Haiku 5.5's higher tier).
    assert seen[0].candidates[0].tokens.total < 21_000
    assert seen[-1].chosen.tokens.total > 100_000
    for n in range(3, 51, 2):  # easy turns: the rule kept Opus and said why
        d = seen[n - 1]
        assert d.switch is not None and d.switch.stayed, n
        assert d.switch.current == OPUS and d.switch.target == HAIKU55
        assert reasons[n - 1].startswith(f"Stayed on {OPUS}, cache warm (estimated")
        assert f"Baseline: staying on {OPUS}." in reasons[n - 1]
    # After the pause nothing was warm: the normal choice, no switching rule.
    assert seen[25].switch is None and "cache assumed cold" in reasons[25]
    for text in reasons:
        assert text.isascii() and "\n" not in text and len(text) < 1200
        assert SECRET not in text
    state = client.app.state.prompt_cache
    assert SECRET.encode() not in repr(state.snapshot()).encode()
    assert all(SECRET not in name for turns in state._accepted.values() for t in turns
               for name in t)  # fmt: skip


def test_switch_never_flips_when_every_prompt_is_easy_after_a_hard_start():
    # Hard first (Opus), then easy turns only. While the hard turn is in the recent
    # history a return is likely and the conversation stays; once the last 10 turns all
    # accepted Haiku 5.5, the saving beats the move and it moves once, never back.
    client, seen, clock, _up = real_client()
    served = []
    ask = lambda t: "HARD design the cache" if t == 2 else f"step {t}: rename a variable"
    for n in range(2, 32):
        clock[0] += 30
        r = client.post("/v1/messages", json=session_body(n, ask))
        served.append(r.headers["x-ecoroute-model"])
    switches = [i for i in range(1, len(served)) if served[i] != served[i - 1]]
    assert served[0] == OPUS and len(switches) == 1
    moved = switches[0]
    assert set(served[moved:]) == {HAIKU55}
    assert all(d.switch.stayed for d in seen[1:moved])
    assert seen[moved].switch.away == 0 and seen[moved].switch.seen == SWITCH_HISTORY_TURNS
    assert seen[moved].switch.saving > SWITCH_MARGIN * seen[moved].switch.move


def _catalog(names):
    return [m for m in MODELS if m["name"] in names]


def _cls(level=Level.INTERNAL):
    return Classification(level)


def _decide(router, names, tokens, warm, history=None, out=0, p=None, level=Level.INTERNAL):
    return router.decide(
        "q", p or p_easy(names), tokens=tokens, out_tokens=out, warm=warm,
        history=history, classification=_cls(level),
    )  # fmt: skip


@pytest.mark.parametrize(
    ("cheap", "prefix", "b_now"),
    [
        (HAIKU45, 100_000, 0.125),  # cold Haiku 4.5
        (HAIKU55, 100_500, 0.0628125),  # cold Haiku 5.5 just over 100k: the higher tier
    ],
)
def test_switch_product_example_warm_opus_is_already_the_cheapest(cheap, prefix, b_now):
    # PRODUCT.md: warm Opus 5.6 reads 100,000 cached tokens for about $0.02. A cold Haiku
    # 4.5 ($0.125) or a cold Haiku 5.5 just over 100k (about $0.063) costs more this very
    # turn, so the normal choice keeps Opus and there is no move to weigh.
    router = Router(_catalog({OPUS, cheap}))
    d = _decide(router, [OPUS, cheap], RequestTokens(0, cache_write=prefix), {OPUS: 100_000})
    assert d.model == OPUS and d.switch is None
    assert d.chosen.cost_usd == pytest.approx(0.02 + (prefix - 100_000) * 5.00 / 1e6)
    assert next(c for c in d.candidates if c.name == cheap).cost_usd == pytest.approx(b_now)
    assert d.headers()["X-EcoRoute-Reason"].startswith(f"Chose {OPUS}: cheapest qualifying")


def test_switch_product_example_stays_on_warm_opus_against_cold_haiku_5_5():
    # PRODUCT.md: 100,000 cached tokens cost about $0.02 on warm Opus 5.6 and $0.0125 on a
    # cold Haiku 5.5 (standard tier), and $0.50 to return to a cold Opus. Haiku 5.5 is
    # cheaper this turn, so the rule weighs the move. Input only (0 output tokens).
    router = Router(_catalog({OPUS, HAIKU55}))
    tokens = RequestTokens(0, cache_write=100_000)
    d = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000})
    s = d.switch
    assert d.model == OPUS and s.stayed and s.target == HAIKU55 and s.forced is None
    a_warm, b_now, b_warm, a_cold = 0.02, 0.0125, 0.001, 0.50
    assert d.chosen.cost_usd == pytest.approx(a_warm)
    assert next(c for c in d.candidates if c.name == HAIKU55).cost_usd == pytest.approx(b_now)
    assert s.write == pytest.approx(b_now - b_warm)  # $0.0115
    assert s.ret == pytest.approx(a_cold - a_warm)  # $0.48
    # No history: q = 1/2, so about 2 turns on Haiku 5.5 and a return almost sure.
    assert s.turns == pytest.approx((1 - 0.5**SWITCH_HORIZON_TURNS) / 0.5)
    assert s.p_return == pytest.approx(1 - 0.5**SWITCH_HORIZON_TURNS)
    assert s.saving == pytest.approx(s.turns * (a_warm - b_warm))  # ~$0.038
    assert s.move == pytest.approx(s.write + s.p_return * s.ret)  # ~$0.491
    assert s.saving < SWITCH_MARGIN * s.move
    # Even when every recent turn accepted Haiku 5.5 it stays: about 7 turns of $0.019
    # do not pay for a 58% chance of the $0.48 cold return.
    full = [frozenset({OPUS, HAIKU55})] * SWITCH_HISTORY_TURNS
    d2 = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000}, history=full)
    assert d2.model == OPUS and d2.switch.stayed
    assert d2.switch.p_return == pytest.approx(1 - (11 / 12) ** SWITCH_HORIZON_TURNS)
    assert d2.switch.saving == pytest.approx(d2.switch.turns * 0.019)
    reason = d2.headers()["X-EcoRoute-Reason"]
    assert reason.startswith(f"Stayed on {OPUS}, cache warm (estimated")
    assert f"rather than move to {HAIKU55}" in reason and "is not above 1.5 x" in reason
    assert f"Baseline: staying on {OPUS}." in reason and "Price basis (estimate)" in reason
    assert reason.isascii() and "\n" not in reason


def test_switch_moves_when_the_saving_clearly_beats_the_move():
    # 10,000 cached tokens and 20,000 new uncached ones each turn, with a history where
    # every turn accepted Haiku 5.5: the saving dwarfs a small prefix's cold return.
    router = Router(_catalog({OPUS, HAIKU55}))
    tokens = RequestTokens(20_000, cache_write=10_000)
    full = [frozenset({OPUS, HAIKU55})] * SWITCH_HISTORY_TURNS
    d = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 10_000}, history=full, out=500)
    s = d.switch
    assert d.model == HAIKU55 and not s.stayed and s.current == OPUS
    assert s.saving > SWITCH_MARGIN * s.move
    reason = d.headers()["X-EcoRoute-Reason"]
    assert f"Moved from warm {OPUS}: estimated saving" in reason and "exceeds 1.5 x" in reason
    assert f"Baseline: staying on {OPUS}." in reason
    # No history: a return is taken as likely, and fewer turns are counted.
    d0 = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 10_000}, out=500)
    assert d0.switch.p_return > s.p_return and d0.switch.turns < s.turns


def test_switch_output_counted_at_most_the_default_not_the_max_tokens_ceiling():
    router = Router(_catalog({OPUS, HAIKU55}))
    tokens = RequestTokens(0, cache_write=100_000)
    small = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000}, out=SWITCH_OUT_TOKENS)
    huge = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000}, out=64_000)
    assert huge.switch.saving == pytest.approx(small.switch.saving)
    assert huge.model == small.model == OPUS


def test_switch_clearance_rise_forces_the_move_whatever_it_costs():
    # Opus 5.6 is warm and the cheapest qualifying would otherwise stay, but this turn is
    # confidential and only Haiku 5.5 (here given a contract) is cleared for it.
    cat = copy.deepcopy(_catalog({OPUS, HAIKU55}))
    for m in cat:
        if m["name"] == HAIKU55:
            m["clearance"] = "confidential"
    router = Router(cat)
    tokens = RequestTokens(0, cache_write=100_000)
    stay = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000})
    assert stay.model == OPUS  # internal content: the rule keeps the warm model
    d = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000}, level=Level.CONFIDENTIAL)
    assert d.model == HAIKU55
    assert d.switch.forced == "clearance" and not d.switch.stayed
    reason = d.headers()["X-EcoRoute-Reason"]
    assert f"Moved off {OPUS}" in reason and "clearance is absolute" in reason
    # Uncleared is never kept, even if only the warm model meets the quality bar.
    hard = {OPUS: 0.95, HAIKU55: 0.1}
    d2 = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000}, p=hard,
                 level=Level.CONFIDENTIAL)  # fmt: skip
    assert d2.model == HAIKU55 and d2.switch.forced == "clearance"


def test_switch_clearance_rise_through_the_gateway():
    # The conversation is on warm Opus 5.6 (internal); the caller labels the next turn
    # confidential, and only Haiku 5.5 (given a contract here) is cleared for it.
    cat = copy.deepcopy(MODELS)
    for m in cat:
        if m["name"] == HAIKU55:
            m["clearance"] = "confidential"
    client, seen, clock, up = real_client(cat)
    hard = lambda t: "HARD design it" if t == 2 else f"step {t}: rename a variable"
    assert (
        client.post("/v1/messages", json=session_body(2, hard)).headers["x-ecoroute-model"] == OPUS
    )
    clock[0] += 30
    r = client.post("/v1/messages", json=session_body(3, hard))
    assert r.headers["x-ecoroute-model"] == OPUS and seen[-1].switch.stayed
    clock[0] += 30
    r = client.post(
        "/v1/messages", json=session_body(4, hard),
        headers={"x-ecoroute-min-level": "confidential"},
    )  # fmt: skip
    assert r.status_code == 200
    assert r.headers["x-ecoroute-model"] == HAIKU55 == up.models[-1]
    assert seen[-1].switch.forced == "clearance"
    assert "clearance is absolute" in r.headers["x-ecoroute-reason"]


def test_switch_quality_bar_forces_the_move():
    router = Router(_catalog({OPUS, HAIKU55}))
    tokens = RequestTokens(0, cache_write=100_000)
    # Haiku 5.5 is warm but this prompt needs Opus: never stay below the bar.
    d = _decide(router, [OPUS, HAIKU55], tokens, {HAIKU55: 100_000},
                p={OPUS: 0.95, HAIKU55: 0.3})  # fmt: skip
    assert d.model == OPUS and d.switch.forced == "quality"
    assert "does not meet the quality bar" in d.headers()["X-EcoRoute-Reason"]


def test_switch_after_ttl_expiry_the_cheapest_acceptable_is_chosen_freely():
    client, seen, clock, _up = real_client()
    hard = lambda t: "HARD design it" if t == 2 else f"step {t}: rename a variable"
    assert (
        client.post("/v1/messages", json=session_body(2, hard)).headers["x-ecoroute-model"] == OPUS
    )
    clock[0] += 60
    r = client.post("/v1/messages", json=session_body(3, hard))  # easy, warm: stays
    assert r.headers["x-ecoroute-model"] == OPUS and seen[-1].switch.stayed
    clock[0] += 301  # past the 5-minute TTL: every model is cold
    r = client.post("/v1/messages", json=session_body(4, hard))
    assert r.headers["x-ecoroute-model"] == HAIKU55
    assert seen[-1].switch is None
    assert "cache assumed cold" in r.headers["x-ecoroute-reason"]


def test_switch_history_holds_names_only_and_is_bounded():
    state = CacheState(max_conversations=2)
    for i in range(SWITCH_HISTORY_TURNS + 5):
        state.remember(b"c1", [OPUS, f"m{i}"])
    turns = state.history(b"c1")
    assert len(turns) == SWITCH_HISTORY_TURNS
    assert turns[-1] == frozenset({OPUS, f"m{SWITCH_HISTORY_TURNS + 4}"})
    state.remember(b"c2", [OPUS])
    state.remember(b"c3", [OPUS])
    assert state.history(b"c1") == () and len(state._accepted) == 2
