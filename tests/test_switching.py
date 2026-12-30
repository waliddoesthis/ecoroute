"""The switching rule (Milestone 1, task 7): a conversation warm on one model moves only
when the expected saving beats the cost of moving, the likely return included.

Prices come from configs/models.yaml (official page, checked 2026-12-29). No paid API is
called: the upstream is a fake transport.
"""

import copy
import json
import random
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
from ecoroute.routing import Router, decision
from ecoroute.routing.decision import (
    SWITCH_HISTORY_TURNS,
    SWITCH_HORIZON_TURNS,
    SWITCH_MARGIN,
    SWITCH_MIN_RUN,
    SWITCH_OUT_TOKENS,
)
from ecoroute.routing.pricing import RequestTokens, model_tokens, request_cost, scale_tokens
from ecoroute.service import EcoRoute

ROOT = Path(__file__).resolve().parents[1]
MODELS = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"]
BY_NAME = {m["name"]: m for m in MODELS}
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


def session_body(n, ask=prompt, system_chars=80_000, tool_chars=8000, first=None):
    """Request n of a Claude Code style session: a 20,000-token system prompt (80,000
    characters) behind a breakpoint, then per turn a tool run (tool_use, an 8,000-character
    tool_result) and the human's next prompt, ask(t), with the breakpoint on the last
    block. The first user message (part of the conversation's identity) never changes:
    prompt(1), or `first`."""
    head = prompt(1) if first is None else first
    messages = [{"role": "user", "content": [{"type": "text", "text": f"{SECRET} {head}"}]}]
    for t in range(2, n + 1):
        messages += [
            {"role": "assistant", "content": [
                {"type": "text", "text": f"reading {t}"},
                {"type": "tool_use", "id": f"t{t}", "name": "Read", "input": {"path": f"{t}.py"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{t}", "content": f"{t} " + "x" * tool_chars},
                {"type": "text", "text": ask(t)},
            ]},
        ]  # fmt: skip
    messages[-1]["content"][-1]["cache_control"] = EPH
    return {
        "model": OPUS, "max_tokens": 32000,
        "system": [{"type": "text", "text": "s" * system_chars, "cache_control": EPH}],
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
    # Hard first (Opus), then easy turns only. On the first two easy turns fewer than
    # SWITCH_MIN_RUN (2) earlier turns in a row accepted Haiku 5.5, so a return is taken as
    # likely and the saving unclear: it stays. Two easy turns later the saving beats the
    # move (a return within Opus's cache lifetime rewrites only what follows the system
    # prompt), so it moves once, at turn 5, and never back.
    client, seen, clock, _up = real_client()
    served = []
    ask = lambda t: "HARD design the cache" if t == 2 else f"step {t}: rename a variable"
    for n in range(2, 32):
        clock[0] += 30
        r = client.post("/v1/messages", json=session_body(n, ask))
        served.append(r.headers["x-ecoroute-model"])
    switches = [i for i in range(1, len(served)) if served[i] != served[i - 1]]
    assert served[0] == OPUS and switches == [3]  # served[3] is turn 5
    moved = switches[0]
    assert set(served[moved:]) == {HAIKU55}
    assert all(d.switch.stayed for d in seen[1:moved])
    assert seen[1].switch.run == 0 and seen[2].switch.run == 1 < SWITCH_MIN_RUN == 2
    s = seen[moved].switch
    assert s.run == 2 and s.away == 1 and s.seen == 3 and not s.stayed and s.forced is None
    assert s.saving > SWITCH_MARGIN * s.move
    assert s.gap_observed and s.gap_seconds == 30 and s.window == 8


def _catalog(names):
    return [m for m in MODELS if m["name"] in names]


def _given(uncached_in, **kw):
    """Counts already in each model's own tokens (as PRODUCT.md's examples are), so the
    tokenizer ratio is not applied (tests/test_tokenizer.py covers estimates)."""
    return RequestTokens(uncached_in, estimated=False, method="given in model tokens", **kw)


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
    d = _decide(router, [OPUS, cheap], _given(0, cache_write=prefix), {OPUS: 100_000})
    assert d.model == OPUS and d.switch is None
    assert d.chosen.cost_usd == pytest.approx(0.02 + (prefix - 100_000) * 5.00 / 1e6)
    assert next(c for c in d.candidates if c.name == cheap).cost_usd == pytest.approx(b_now)
    assert d.headers()["X-EcoRoute-Reason"].startswith(f"Chose {OPUS}: cheapest qualifying")


def test_switch_product_example_stays_on_warm_opus_against_cold_haiku_5_5():
    # PRODUCT.md: 100,000 cached tokens cost about $0.02 on warm Opus 5.6 and $0.0125 on a
    # cold Haiku 5.5 (standard tier), and $0.50 to return to a cold Opus. Haiku 5.5 is
    # cheaper this turn, so the rule weighs the move. Input only (0 output tokens).
    router = Router(_catalog({OPUS, HAIKU55}))
    tokens = _given(0, cache_write=100_000)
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
    reason = d.headers()["X-EcoRoute-Reason"]
    assert reason.startswith(f"Stayed on {OPUS}, cache warm (estimated")
    assert f"no earlier turn in a row accepted {HAIKU55}" in reason and "unclear" in reason
    # No first-breakpoint size is given, so a return inside the cache lifetime is priced
    # as cold as a later one; no timing is given, so SWITCH_TURN_SECONDS (60 s) is assumed.
    assert s.ret_soon == pytest.approx(s.ret) and not s.gap_observed and s.window == 3
    # 10 easy turns in a row: q = 1/12, a 58% chance of the $0.48 return within 10 turns,
    # about 7 turns of $0.019 saved. Still not enough: it stays.
    ten = [frozenset({OPUS, HAIKU55})] * 10
    d10 = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000}, history=ten)
    s10 = d10.switch
    assert d10.model == OPUS and s10.stayed and s10.run == 10
    assert s10.p_return == pytest.approx(1 - (11 / 12) ** SWITCH_HORIZON_TURNS)
    assert s10.saving < SWITCH_MARGIN * s10.move
    assert "is not above 2 x" in d10.headers()["X-EcoRoute-Reason"]
    # A long all-easy history (50 turns in a row accepted Haiku 5.5): q = 1/52, so the
    # return is unlikely (p 0.18) and about 9.2 turns of $0.019 are saved, about 1.8 x the
    # move. With SWITCH_MARGIN = 2 that edge counts as unclear, so it stays.
    full = [frozenset({OPUS, HAIKU55})] * SWITCH_HISTORY_TURNS
    d2 = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000}, history=full)
    s2 = d2.switch
    assert SWITCH_HISTORY_TURNS == 50 and s2.run == 50
    q = 1 / 52
    p_return = 1 - (1 - q) ** SWITCH_HORIZON_TURNS
    p_soon = 1 - (1 - q) ** 3
    assert s2.p_return == pytest.approx(p_return) and s2.p_soon == pytest.approx(p_soon)
    assert s2.turns == pytest.approx(p_return / q)
    assert s2.saving == pytest.approx(s2.turns * (a_warm - b_warm))  # ~$0.174
    assert s2.move == pytest.approx((b_now - b_warm) + p_return * (a_cold - a_warm))  # ~$0.096
    assert s2.move < s2.saving < SWITCH_MARGIN * s2.move
    assert d2.model == OPUS and s2.stayed and s2.forced is None
    reason = d2.headers()["X-EcoRoute-Reason"]
    assert "is not above 2 x" in reason
    assert f"the last 50 earlier turns in a row accepted {HAIKU55}" in reason
    # When the 100,000 tokens are all system prompt (the first breakpoint) and turns come
    # every 30 s, a return within the 5-minute lifetime rewrites nothing: the move is
    # cheaper and the saving clears the margin, so it moves.
    d3 = router.decide(
        "q", p_easy([OPUS, HAIKU55]), tokens=tokens, out_tokens=0, warm={OPUS: 100_000},
        history=full, classification=_cls(), turn_seconds=30, stable_prefix=100_000,
    )  # fmt: skip
    s3 = d3.switch
    assert d3.model == HAIKU55 and s3.ret_soon == 0 and s3.window == 8 and s3.gap_observed
    assert s3.move == pytest.approx((b_now - b_warm) + (s3.p_return - s3.p_soon) * s3.ret)
    assert s3.saving > SWITCH_MARGIN * s3.move and not s3.stayed and s3.forced is None
    reason = d3.headers()["X-EcoRoute-Reason"]
    assert f"Moved from warm {OPUS}: estimated saving" in reason and "exceeds 2 x" in reason
    assert f"the last 50 earlier turns in a row accepted {HAIKU55}" in reason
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
    assert f"Moved from warm {OPUS}: estimated saving" in reason and "exceeds 2 x" in reason
    assert f"Baseline: staying on {OPUS}." in reason
    # No history: a return is taken as likely, fewer turns are counted, and the saving is
    # unclear, so it stays whatever the numbers say.
    d0 = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 10_000}, out=500)
    assert d0.switch.p_return > s.p_return and d0.switch.turns < s.turns
    assert d0.model == OPUS and d0.switch.stayed and d0.switch.seen == 0
    assert "no earlier turn in a row accepted" in d0.headers()["X-EcoRoute-Reason"]


def test_switch_output_counted_at_most_the_default_not_the_max_tokens_ceiling():
    router = Router(_catalog({OPUS, HAIKU55}))
    tokens = _given(0, cache_write=100_000)
    # The cap is the default answer length (Haiku 4.5 basis) in each model's own tokens:
    # SWITCH_OUT_TOKENS x 1.3 on both models here (tokens_per_estimate in the catalog).
    cap = {scale_tokens(m, SWITCH_OUT_TOKENS) for m in _catalog({OPUS, HAIKU55})}
    assert cap == {round(SWITCH_OUT_TOKENS * 1.3)}
    small = _decide(router, [OPUS, HAIKU55], tokens, {OPUS: 100_000}, out=cap.pop())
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


# Switch counting for the session tests below. A discretionary switch is a move the rule
# chose away from a warm model (d.switch set, not stayed, not forced). A discretionary
# flip-back is a discretionary switch back to the model the previous discretionary switch
# left, with no other move in between. Not counted: a move after the cache expired
# (everything cold, d.switch is None: moving is free) and a move forced by the quality bar
# or by clearance (required, whatever it costs). Those are not flips.
def switch_counts(served, seen):
    disc, flips, left = [], [], None
    for i in range(1, len(served)):
        if served[i] == served[i - 1]:
            continue
        s = seen[i].switch
        if s is not None and not s.stayed and s.forced is None:
            disc.append(i + 1)  # turn number
            if served[i] == left:
                flips.append(i + 1)
            left = served[i - 1]
        else:
            left = None
    return disc, flips


def est_cost(seen):
    """The session's estimated cost: each turn's served model priced on its own cache
    state (Candidate.tokens, counted in that model's own tokens), with 500 output tokens a
    turn (max_tokens is a ceiling)."""
    by = BY_NAME
    total = 0.0
    for d in seen:
        t = model_tokens(by[d.model], d.chosen.tokens)
        total += request_cost(
            by[d.model], t.uncached_in, t.cache_read, t.cache_write, 500, cache_ttl=t.cache_ttl
        ).usd
    return total


def run_session(turns, ask, gap=30, pause=None, **body):
    client, seen, clock, up = real_client()
    served = []
    for n in range(1, turns + 1):
        clock[0] += pause(n) if pause else gap
        r = client.post("/v1/messages", json=session_body(n, ask, first=ask(1), **body))
        assert r.status_code == 200
        served.append(r.headers["x-ecoroute-model"])
        reason = r.headers["x-ecoroute-reason"]
        assert reason.isascii() and "\n" not in reason and "estimate" in reason
        assert SECRET not in reason
    assert served == up.models
    return served, seen


def test_switch_50_turn_session_counts_no_discretionary_switch():
    # The original alternating session: the move at turn 2 is forced (quality bar).
    served, seen = run_session(50, prompt, pause=lambda n: 400 if n == 26 else 60)
    disc, flips = switch_counts(served, seen)
    assert disc == [] and flips == []
    assert seen[1].switch.forced == "quality"


def test_switch_50_turn_session_with_ttl_pauses_before_easy_turns():
    # 400 s (past the 5-minute TTL) before turns 11, 21, 31 and 41 (easy): every cache has
    # expired, so the cheapest acceptable model is chosen freely (a free move, no rule),
    # and the next hard turn moves back to Opus by the quality bar (required).
    pauses = {11, 21, 31, 41}
    served, seen = run_session(50, prompt, pause=lambda n: 400 if n in pauses else 60)
    for n in pauses:
        assert served[n - 1] == HAIKU55 and seen[n - 1].switch is None, n
        assert served[n] == OPUS and seen[n].switch.forced == "quality", n
    disc, flips = switch_counts(served, seen)
    assert len(disc) <= 1 and flips == []
    # The pace is the median gap, so a few long pauses do not change it.
    assert all(d.switch.gap_seconds == 60 for d in seen[2:] if d.switch and d.switch.seen > 2)


def test_switch_50k_system_one_hard_then_58_easy_moves_once():
    # A 50,000-token system prompt, one hard turn (Opus), then 58 easy turns, 30 s apart.
    # Turns 2 and 3 stay (fewer than SWITCH_MIN_RUN = 2 earlier easy turns in a row: a
    # return is likely, the saving unclear). Turn 4 moves to Haiku 5.5: a return inside
    # Opus's 5-minute cache lifetime (last read 30 s before) would still read the system
    # prompt and rewrite only the ~4,000 tokens after it. It never returns. Before task 7b
    # (q never below 1/12, return always cold) it stayed on Opus for all 59 turns: about
    # $2.67 estimated against about $0.66 now (500 output tokens a turn; $0.63 with the
    # move at turn 3 under SWITCH_MIN_RUN = 1).
    # Sizes in the models' own tokens (Opus 5.6 and Haiku 5.5 count characters / 4 x1.3):
    # 153,846 characters is 38,461 estimated tokens, 50,000 of theirs; 6,154 tool
    # characters a turn about 2,000 of theirs, as before the tokenizer ratio.
    ask = lambda t: "HARD design the cache" if t == 1 else f"step {t}: rename a variable"
    served, seen = run_session(59, ask, system_chars=153_846, tool_chars=6154)
    assert served[:3] == [OPUS, OPUS, OPUS] and set(served[3:]) == {HAIKU55}
    disc, flips = switch_counts(served, seen)
    assert disc == [4] and flips == []
    assert seen[1].switch.stayed and seen[1].switch.run == 0
    assert seen[2].switch.stayed and seen[2].switch.run == 1 < SWITCH_MIN_RUN
    assert "only 1 earlier turn in a row accepted" in seen[2].steps[-1]
    s = seen[3].switch
    assert s.run == 2 and s.window == 8 and s.gap_observed
    assert s.age_observed and s.age_seconds == 30
    assert s.ret_soon < s.ret / 10 and s.saving > SWITCH_MARGIN * s.move
    assert "within its 5m cache lifetime" in seen[3].steps[-1]
    assert est_cost(seen) < 0.7


def test_switch_100k_session_85_percent_easy_moves_when_it_pays_never_flips(monkeypatch):
    # About 80,000 to 130,000 tokens (an 80,000-token system prompt, 500 tokens a turn),
    # 100 turns 30 s apart, each easy with probability 0.85 (turn 1 hard). In every seed
    # the rule moves to Haiku 5.5 at least once, each time because the estimated saving
    # beats SWITCH_MARGIN (2) x the move; a hard turn then moves back by the quality bar
    # (required, not a flip). Before task 7b it never left Opus. Over the seeds the session
    # costs less (estimated) than staying on Opus throughout; a single seed can lose when a
    # long easy run outlasts Opus's cache and the next hard turn pays the cold return.
    # Discretionary moves per seed (SWITCH_MIN_RUN = 2, SWITCH_MARGIN = 2): 2, 2, 2, 3, 4
    # (4, 3, 3, 3, 4 with 1 and 1.5). The cap of 4 a seed is that worst case, no margin:
    # a rule that moved on every short easy run would exceed it.
    # The sizes are in the models' own tokens: Opus 5.6 and Haiku 5.5 count characters / 4
    # x1.3 (tokenizer ratio), so 246,152 characters is 61,538 estimated tokens, 80,000 of
    # theirs, and 1,538 tool characters a turn about 500 of theirs.
    sizes = {"system_chars": 246_152, "tool_chars": 1538}
    total = 0.0
    for seed in range(5):
        rng = random.Random(seed)
        hard = {t for t in range(1, 101) if t == 1 or rng.random() >= 0.85}
        ask = lambda t, h=hard: f"step {t}: " + ("HARD fix it" if t in h else "rename it")
        served, seen = run_session(100, ask, **sizes)
        disc, flips = switch_counts(served, seen)
        assert disc and flips == [], seed
        assert len(disc) <= 4, (seed, disc)
        for n in disc:
            s = seen[n - 1].switch
            assert s.run >= SWITCH_MIN_RUN and s.saving > SWITCH_MARGIN * s.move
        assert model_tokens(BY_NAME[OPUS], seen[-1].chosen.tokens).total > 100_000
        total += est_cost(seen)
    monkeypatch.setattr(decision, "SWITCH_MIN_RUN", 10**9)  # the rule never moves by choice
    served, seen = run_session(100, lambda t: "HARD fix it" if t == 1 else "rename it", **sizes)
    assert set(served) == {OPUS}
    assert total < 5 * est_cost(seen)


def _pause_session(pause):
    # A 50,000-token system prompt; turns 1-5 hard and 6-10 easy, 5 s apart (an agent
    # loop), except `pause` seconds before turn 7.
    client, seen, clock, _up = real_client()
    ask = lambda t: f"step {t}: " + ("HARD design the cache" if t <= 5 else "rename a variable")
    served = []
    for n in range(1, 11):
        clock[0] += pause if n == 7 else 5
        body = session_body(n, ask, first=ask(1), system_chars=200_000)
        r = client.post("/v1/messages", json=body)
        assert r.status_code == 200
        served.append(r.headers["x-ecoroute-model"])
    return served, seen


def test_switch_return_window_counts_the_time_since_the_warm_model_was_read():
    # A user resumes after 290 s: Opus 5.6 was last read at turn 6, so its 5-minute cache
    # has 10 s left. Only a return on the very next turn (5 s later) would still find it
    # warm: W = ceil((300 - 290) / 5) - 1 = 1, p_soon = 1 - (2/3)^1 = 1/3, and the likely
    # return is mostly a cold rewrite (move about $0.273 against a $0.119 saving): stay.
    # Assuming the previous turn read Opus one gap (5 s) ago, as before, gave W = 10,
    # p_soon 0.98 and a $0.071 move: it would have moved on the money alone. (Both models
    # count the estimate x1.3, their tokenizer ratio: $0.21, $0.09 and $0.0545 before it.)
    served, seen = _pause_session(290)
    s = seen[6].switch
    assert served[6] == OPUS and s.stayed and s.forced is None and s.current == OPUS
    assert s.age_observed and s.age_seconds == 290 and s.gap_seconds == 5
    assert s.run == 1 and s.window == 1 and s.p_soon == pytest.approx(1 / 3)
    assert s.move == pytest.approx(0.273, abs=0.005) and s.saving < s.move
    assert "last read 290 s ago, observed" in seen[6].steps[-1]
    # Without the pause the same turn finds Opus read 5 s ago: W = 10, a cheap move.
    _served, fast = _pause_session(5)
    f = fast[6].switch
    assert f.age_seconds == 5 and f.window == 10 and f.p_soon == pytest.approx(0.983, abs=0.001)
    assert f.move == pytest.approx(0.0708, abs=0.001) and f.saving > f.move
    assert f.saving == pytest.approx(s.saving)
    # A library caller without timing keeps the documented assumption (one gap ago).
    router = Router(_catalog({OPUS, HAIKU55}))
    tokens = _given(0, cache_write=100_000)
    full = [frozenset({OPUS, HAIKU55})] * 5
    kw = {
        "tokens": tokens, "out_tokens": 0, "warm": {OPUS: 100_000}, "history": full,
        "classification": _cls(), "turn_seconds": 30, "stable_prefix": 100_000,
    }  # fmt: skip
    assumed = router.decide("q", p_easy([OPUS, HAIKU55]), **kw).switch
    one_gap = router.decide("q", p_easy([OPUS, HAIKU55]), warm_age={OPUS: 30}, **kw).switch
    assert not assumed.age_observed and assumed.age_seconds == 30 and assumed.window == 8
    assert one_gap.age_observed and one_gap.window == 8 and one_gap.move == assumed.move


def test_switch_return_is_cold_when_the_warm_model_has_already_expired():
    # Opus 5.6 last read 300 s or more ago (its 5-minute cache is gone): no turn on
    # Haiku 5.5 leaves a return inside its lifetime, so W = 0, p_soon = 0 and every
    # return is priced as a cold rewrite, even though all 100,000 tokens are system prompt.
    router = Router(_catalog({OPUS, HAIKU55}))
    tokens = _given(0, cache_write=100_000)
    full = [frozenset({OPUS, HAIKU55})] * SWITCH_HISTORY_TURNS
    kw = {
        "tokens": tokens, "out_tokens": 0, "warm": {OPUS: 100_000}, "history": full,
        "classification": _cls(), "turn_seconds": 30, "stable_prefix": 100_000,
    }  # fmt: skip
    warm = router.decide("q", p_easy([OPUS, HAIKU55]), warm_age={OPUS: 30}, **kw).switch
    assert warm.window == 8 and warm.p_soon > 0 and warm.ret_soon == 0
    for age in (300, 400):
        s = router.decide("q", p_easy([OPUS, HAIKU55]), warm_age={OPUS: age}, **kw).switch
        assert s.age_observed and s.age_seconds == age, age
        assert s.window == 0 and s.p_soon == 0, age
        assert s.move == pytest.approx(s.write + s.p_return * s.ret), age
        assert s.move > warm.move, age
    # Through the gateway an expired cache is not warm at all: no rule, a free choice.
    served, seen = _pause_session(310)
    assert seen[6].switch is None and served[6] == HAIKU55


def test_switch_window_follows_the_observed_pace_and_the_ttl():
    router = Router(_catalog({OPUS, HAIKU55}))
    full = [frozenset({OPUS, HAIKU55})] * 5
    for ttl, gap, window in [
        ("5m", 30, 8), ("5m", 45, 5), ("5m", 60, 3), ("5m", 150, 0), ("5m", 400, 0),
        ("1h", 60, SWITCH_HORIZON_TURNS),
    ]:  # fmt: skip
        tokens = _given(0, cache_write=100_000, cache_ttl=ttl)
        d = router.decide(
            "q", p_easy([OPUS, HAIKU55]), tokens=tokens, out_tokens=0,
            warm={OPUS: 100_000}, history=full, classification=_cls(), turn_seconds=gap,
        )  # fmt: skip
        # A return after j turns on B starts about (j + 1) gaps after Opus's last refresh,
        # so it finds Opus warm only when (j + 1) * gap < TTL.
        assert d.switch.window == window, (ttl, gap)
        if ttl == "5m":
            assert (window + 1) * gap < 300 or window == 0
            assert (window + 2) * gap >= 300


def test_switch_pace_is_the_median_gap():
    clock = [0.0]
    state = CacheState(clock=lambda: clock[0])
    assert state.pace(b"c") is None
    for t in (0, 30, 60, 500, 530):
        state.remember(b"c", [OPUS], at=t)
    # gaps 30, 30, 440, 30 and, to now (560), 30: median 30.
    assert state.pace(b"c", now=560) == 30


def test_switch_history_skips_client_pinned_turns_and_retries():
    client, _seen, clock, _up = real_client()
    state = client.app.state.prompt_cache
    ask = lambda t: f"step {t}: rename a variable"
    client.post("/v1/messages", json=session_body(2, ask))
    (conv,) = state._accepted
    assert len(state.history(conv)) == 1
    clock[0] += 5
    client.post("/v1/messages", json=session_body(2, ask))  # the same request again
    assert len(state.history(conv)) == 1
    clock[0] += 5
    pinned = {**session_body(3, ask), "model": HAIKU55}  # the cheapest: the client keeps it
    r = client.post("/v1/messages", json=pinned)
    assert r.headers["x-ecoroute-model"] == HAIKU55
    assert len(state.history(conv)) == 1
    clock[0] += 5
    client.post("/v1/messages", json=session_body(4, ask))
    assert len(state.history(conv)) == 2


def test_switch_return_window_uses_the_warm_models_own_entry_ttl():
    # A 1h request while Opus 5.6 holds 5-minute entries: a read keeps an entry's own TTL
    # (prompt-caching docs), so a return finds Opus cold once 5 minutes have passed,
    # whatever TTL the request asks for.
    router = Router(_catalog({OPUS, HAIKU55}))
    tokens = _given(0, cache_write=100_000, cache_ttl="1h")
    full = [frozenset({OPUS, HAIKU55})] * SWITCH_HISTORY_TURNS
    kw = {
        "tokens": tokens, "out_tokens": 0, "warm": {OPUS: 100_000}, "history": full,
        "classification": _cls(), "turn_seconds": 30, "stable_prefix": 100_000,
    }  # fmt: skip
    easy = p_easy([OPUS, HAIKU55])
    for age in (300, 400):
        s = router.decide("q", easy, warm_age={OPUS: age}, warm_ttl={OPUS: "5m"}, **kw).switch
        assert s.ttl == "5m" and s.window == 0 and s.p_soon == 0, age
        assert s.move == pytest.approx(s.write + s.p_return * s.ret), age
        # Priced by the request's 1h TTL instead, the same return looked warm.
        hour = router.decide("q", easy, warm_age={OPUS: age}, **kw).switch
        assert hour.ttl == "1h" and hour.window == SWITCH_HORIZON_TURNS, age
        assert s.move > hour.move, age
    # Within the 5 minutes, the window is the 5m one (30 s turns: 8), not the horizon.
    s = router.decide("q", easy, warm_age={OPUS: 30}, warm_ttl={OPUS: "5m"}, **kw).switch
    assert s.ttl == "5m" and s.window == 8
    # A's 1h entries on a 5m request: the entries' hour counts.
    short = {**kw, "tokens": _given(0, cache_write=100_000, cache_ttl="5m")}
    s = router.decide("q", easy, warm_age={OPUS: 400}, warm_ttl={OPUS: "1h"}, **short).switch
    assert s.ttl == "1h" and s.window == SWITCH_HORIZON_TURNS


def test_switch_gateway_passes_the_warm_models_entry_ttl():
    # Turns 1-2 (hard) write Opus 5.6's cache with 5-minute breakpoints; from turn 3 the
    # client asks for a 1h system breakpoint. Opus's entries keep their 5 minutes.
    client, seen, clock, _up = real_client()
    ask = lambda t: f"step {t}: " + ("HARD design the cache" if t <= 2 else "rename a variable")
    for n in range(1, 4):
        clock[0] += 30
        body = session_body(n, ask, first=ask(1), system_chars=200_000)
        if n == 3:
            body["system"][0]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
        assert client.post("/v1/messages", json=body).status_code == 200
    (conv,) = client.app.state.prompt_cache._accepted
    assert client.app.state.prompt_cache.ttls(conv) == {OPUS: "5m"}
    d = seen[-1]
    assert d.chosen.tokens.cache_ttl == "1h"
    assert d.switch.current == OPUS and d.switch.ttl == "5m" and d.switch.window == 8


def test_switch_entry_ttls_hold_names_only_and_take_the_shortest():
    clock = [0.0]
    state = CacheState(clock=lambda: clock[0])
    assert state.ttls(b"c") == {}
    from ecoroute.gateway.sessions import Prefixes

    mixed = Prefixes(points=((b"k1", 10), (b"k2", 20)), marks=((0, "1h"), (1, "5m")))
    state.record(b"c", OPUS, mixed, None, started=0.0)
    state.record(b"c", HAIKU55, Prefixes(points=((b"k1", 10),), marks=((0, "1h"),)), None, 0.0)
    assert state.ttls(b"c") == {OPUS: "5m", HAIKU55: "1h"}
    clock[0] = 301.0  # Opus's 5m entry is gone, its 1h entry lives
    assert state.ttls(b"c") == {OPUS: "1h", HAIKU55: "1h"}
    clock[0] = 3601.0
    assert state.ttls(b"c") == {}
