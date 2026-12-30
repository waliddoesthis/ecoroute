"""Token estimates per model tokenizer (pre-M2, task 2).

characters / 4 is the Claude Haiku 4.5 tokenizer basis (ratio 1.0). The catalog gives each
newer Claude model its ratio, from Anthropic's pricing page (read 2026-12-30): "Claude 4.7
and later models and Claude Mythos Preview use a newer tokenizer [...]. This tokenizer
produces approximately 30% more tokens for the same text." Estimates are counted as each
model's own tokens before pricing; billed or caller-given counts never are. No paid API is
called: the upstream is a fake transport or the dry-run backend.
"""

import asyncio
import copy
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from ecoroute.confidentiality import Classification, Level
from ecoroute.gateway import AnthropicBackend, EchoBackend, EchoMessagesBackend, create_app
from ecoroute.gateway.anthropic import request_tokens
from ecoroute.gateway.sessions import CacheState, Prefixes
from ecoroute.predictors import ModelMeanPredictor
from ecoroute.routing import Router
from ecoroute.routing.decision import DEFAULT_OUT_TOKENS, SWITCH_OUT_TOKENS
from ecoroute.routing.pricing import (
    TOKENIZER_BASIS,
    RequestTokens,
    model_tokens,
    request_cost,
    scale_tokens,
    tokenizer_note,
    tokens_per_estimate,
)
from ecoroute.service import EcoRoute

ROOT = Path(__file__).resolve().parents[1]
MODELS = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"]
PROVIDERS = yaml.safe_load((ROOT / "configs/providers.yaml").read_text())["providers"]
BY = {m["name"]: m for m in MODELS}
HAIKU45, HAIKU55, OPUS = "claude-haiku-4-5", "claude-haiku-5-5", "claude-opus-5-6"
NEWER = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-sonnet-5-6", "claude-opus-5-5",
         "claude-opus-5-6"]  # fmt: skip
RATIO = 1.3  # "approximately 30% more tokens for the same text" (official pricing page)
SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
SECRET = "tangerine-osprey-tokenizer"  # must never show up in a header or the cache state


def _cls():
    return Classification(Level.INTERNAL)


def _without_ratio(m):
    m = copy.deepcopy(m)
    for k in ("tokens_per_estimate", "tokenizer_source", "tokenizer_checked"):
        m.pop(k, None)
    return m


def test_catalog_ratios_come_from_the_official_page_with_the_date():
    assert tokens_per_estimate(BY[HAIKU45]) == 1.0
    for name in NEWER:
        m = BY[name]
        assert tokens_per_estimate(m) == RATIO, name
        assert m["tokenizer_source"] == SOURCE and m["tokenizer_checked"] == "2026-12-30", name
    # Models the docs say nothing about have no ratio: unknown, counted x1.0.
    for m in MODELS:
        if m["provider"] != "anthropic":
            assert "tokens_per_estimate" not in m and tokens_per_estimate(m) is None
            assert scale_tokens(m, 1234) == 1234
    with pytest.raises(ValueError):
        tokens_per_estimate({"name": "x", "tokens_per_estimate": 0})


def test_same_text_newer_models_estimate_the_ratio_times_haiku_4_5():
    text = "def f(x):\n    return x * 2  # double it\n" * 500
    body = {
        "model": OPUS, "max_tokens": 100,
        "system": [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "explain " + text[:4000]}],
    }  # fmt: skip
    base = request_tokens(body)
    assert TOKENIZER_BASIS in base.method and base.estimated
    h45 = model_tokens(BY[HAIKU45], base)
    assert h45 == base  # the basis itself
    for name in NEWER:
        mine = model_tokens(BY[name], base)
        assert mine.uncached_in == round(RATIO * h45.uncached_in), name
        assert mine.cache_write == round(RATIO * h45.cache_write), name
        assert mine.cache_read == 0 and mine.cache_ttl == base.cache_ttl
        assert mine.total == pytest.approx(RATIO * h45.total, abs=2)
        assert f"x1.3 for {name}'s tokenizer" in mine.method and mine.estimated
    reads = RequestTokens(100, cache_read=1000, cache_write=10)
    assert model_tokens(BY[OPUS], reads).cache_read == 1300


@pytest.mark.parametrize(("ratio", "tier"), [(RATIO, "over 100000 tokens"), (None, "standard")])
def test_90k_basis_tokens_cross_haiku_5_5_tier_only_with_its_ratio(ratio, tier):
    # 90,000 tokens on the Haiku 4.5 basis are 117,000 Haiku 5.5 tokens: over its
    # 100,000-token threshold (counted in its own tokens). Without the ratio they are not.
    m = BY[HAIKU55] if ratio else _without_ratio(BY[HAIKU55])
    tokens = RequestTokens(90_000)
    d = Router([m]).decide("q", {HAIKU55: 0.9}, tokens=tokens, out_tokens=0,
                           classification=_cls())  # fmt: skip
    c = d.chosen
    assert c.cost.tier == tier and c.cost.prompt_tokens == (117_000 if ratio else 90_000)
    lc = m["long_context_price"]
    price = lc["price_in_per_mtok"] if ratio else m["price_in_per_mtok"]
    assert c.cost_usd == pytest.approx(c.cost.prompt_tokens * price / 1e6)
    if ratio:
        assert "x1.3 the Haiku 4.5 basis" in d.steps[-1]
    else:
        assert f"tokenizer ratio unknown for {HAIKU55}, counted x1.0" in d.steps[-1]


def test_billed_or_given_counts_are_never_rescaled():
    billed = RequestTokens(90_000, cache_read=5_000, estimated=False, method="billed usage")
    for name in NEWER:
        assert model_tokens(BY[name], billed) is billed
    # A caller's count (in_tokens) is the model's own: Haiku 5.5 stays in its standard tier.
    m = BY[HAIKU55]
    d = Router([m]).decide("q", {HAIKU55: 0.9}, in_tokens=90_000, out_tokens=0,
                           classification=_cls())  # fmt: skip
    assert d.chosen.cost.tier == "standard" and d.chosen.cost.prompt_tokens == 90_000
    assert d.chosen.cost_usd == pytest.approx(request_cost(m, 90_000).usd)
    assert "x1.3" not in d.chosen.cost.label()
    # true_cost: as given by default, scaled only when the caller says it is an estimate.
    router = Router([m])
    assert router.true_cost(m, 90_000, 0)[0] == pytest.approx(90_000 * 0.10 / 1e6)
    assert router.true_cost(m, 90_000, 0, estimated=True)[0] == pytest.approx(117_000 * 0.50 / 1e6)


def test_decide_compares_models_in_their_own_tokens():
    names = [HAIKU45, HAIKU55, OPUS]
    router = Router([BY[n] for n in names])
    prompt = "x" * 40_000  # 10,000 tokens on the Haiku 4.5 basis
    d = router.decide(prompt, {n: 0.9 for n in names}, classification=_cls())
    cost = {c.name: c for c in d.candidates}
    # Input x1.3 on the newer models; the default answer length (500 basis tokens) too.
    assert cost[HAIKU45].cost_usd == pytest.approx(
        request_cost(BY[HAIKU45], 10_000, out=DEFAULT_OUT_TOKENS).usd
    )
    for n in (HAIKU55, OPUS):
        assert cost[n].out_tokens == 650
        assert cost[n].cost_usd == pytest.approx(request_cost(BY[n], 13_000, out=650).usd)
        assert cost[n].tokens.total == 10_000  # kept on the basis; priced as 13,000
    assert d.model == HAIKU55
    # A max_tokens limit is already in the model's own tokens: not scaled.
    lim = router.decide(prompt, {n: 0.9 for n in names}, out_tokens=1_000,
                        out_source="max_tokens", classification=_cls())  # fmt: skip
    assert {c.out_tokens for c in lim.candidates} == {1_000}
    op = next(c for c in lim.candidates if c.name == OPUS)
    assert op.cost_usd == pytest.approx(request_cost(BY[OPUS], 13_000, out=1_000).usd)


def test_switch_move_cost_uses_each_models_own_tokens():
    # 70,000 cached tokens (Haiku 4.5 basis), warm on Opus 5.6: 91,000 of its tokens and
    # of Haiku 5.5's, which stays under Haiku 5.5's 100,000 threshold.
    router = Router([BY[OPUS], BY[HAIKU55]])
    tokens = RequestTokens(0, cache_write=70_000)
    d = router.decide("q", {OPUS: 0.9, HAIKU55: 0.9}, tokens=tokens, out_tokens=0,
                      warm={OPUS: 70_000}, classification=_cls())  # fmt: skip
    s = d.switch
    assert s is not None and s.current == OPUS and s.target == HAIKU55

    def usd(name, read, write):
        return request_cost(BY[name], 0, read, write).usd

    a_warm, a_cold = usd(OPUS, 91_000, 0), usd(OPUS, 0, 91_000)
    b_now, b_warm = usd(HAIKU55, 0, 91_000), usd(HAIKU55, 91_000, 0)
    assert s.write == pytest.approx(b_now - b_warm)
    assert s.ret == pytest.approx(a_cold - a_warm)
    assert s.saving == pytest.approx(s.turns * (a_warm - b_warm))
    assert d.chosen.cost_usd == pytest.approx(a_warm)
    # Without the ratios the same request is priced on 70,000 tokens: a smaller move.
    plain = Router([_without_ratio(BY[OPUS]), _without_ratio(BY[HAIKU55])])
    p = plain.decide("q", {OPUS: 0.9, HAIKU55: 0.9}, tokens=tokens, out_tokens=0,
                     warm={OPUS: 70_000}, classification=_cls()).switch  # fmt: skip
    assert s.move == pytest.approx(RATIO * p.move) and s.saving == pytest.approx(RATIO * p.saving)
    # The output cap SWITCH_OUT_TOKENS (an assumed answer length, basis tokens) is counted
    # as each model's own tokens: with the default output, 650 on both.
    dd = router.decide("q", {OPUS: 0.9, HAIKU55: 0.9}, tokens=tokens, warm={OPUS: 70_000},
                       classification=_cls()).switch  # fmt: skip
    out = round(SWITCH_OUT_TOKENS * RATIO)
    a_w = request_cost(BY[OPUS], 0, 91_000, 0, out).usd
    b_w = request_cost(BY[HAIKU55], 0, 91_000, 0, out).usd
    assert dd.saving == pytest.approx(dd.turns * (a_w - b_w))
    assert "basis tokens, x each tokenizer ratio" in d.steps[-1]


def test_sessions_billed_cap_is_compared_in_basis_tokens():
    # The provider billed 6,500 cached tokens (Opus 5.6's own) through a prefix estimated
    # at 10,000 basis tokens: that is 5,000 basis tokens at x1.3, not 6,500.
    state = CacheState(clock=lambda: 0.0)
    pre = Prefixes(points=((b"k" * 16, 10_000),), marks=((0, "5m"),))
    usage = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 6_500}
    state.record(b"c", OPUS, pre, usage, started=0.0)
    assert state.warm(b"c", pre) == {OPUS: 6_500}  # no ratio given: x1.0, as before
    assert state.warm(b"c", pre, ratios={OPUS: RATIO}) == {OPUS: 5_000}
    assert state.warm(b"c", pre, ratios={HAIKU45: 1.0}) == {OPUS: 6_500}
    # A billed count above the estimate never raises it.
    state.record(b"d", OPUS, pre, {"cache_read_input_tokens": 0,
                                   "cache_creation_input_tokens": 50_000}, started=0.0)  # fmt: skip
    assert state.warm(b"d", pre, ratios={OPUS: RATIO}) == {OPUS: 10_000}


def _recording_client(upstream):
    catalog = copy.deepcopy([m for m in MODELS if m["provider"] == "anthropic"])
    anchors = sorted({m["anchor"]["model"] for m in catalog})
    base = ModelMeanPredictor().fit(np.zeros((2, 1)), np.full((2, len(anchors)), 0.9), anchors)
    eco = EcoRoute(base, "fake", catalog)
    names = [m["name"] for m in eco.catalog]
    eco.embed = lambda texts: np.zeros((len(texts), 1), np.float32)
    # Only Opus 5.6 qualifies, so it serves every turn and its cache becomes warm.
    eco.predictor.predict_one = lambda x: {n: (0.9 if n == OPUS else 0.5) for n in names}
    seen, route = [], eco.route

    def recording_route(*a, **kw):
        seen.append(route(*a, **kw))
        return seen[-1]

    eco.route = recording_route
    if upstream is None:
        backend = EchoMessagesBackend()
    else:
        backend = AnthropicBackend(PROVIDERS, env={}, transport=httpx.MockTransport(upstream))
    app = create_app(eco, EchoBackend(), messages_backend=backend, providers=PROVIDERS)
    return TestClient(app), seen


def _body(turns, system_chars=40_000):
    messages = [{"role": "user", "content": f"{SECRET} rename a variable"}]
    for t in range(2, turns + 1):
        messages += [{"role": "assistant", "content": f"done {t}"},
                     {"role": "user", "content": f"step {t}: rename another"}]  # fmt: skip
    return {
        "model": OPUS, "max_tokens": 1000,
        "system": [{"type": "text", "text": "s" * system_chars,
                    "cache_control": {"type": "ephemeral"}}],
        "messages": messages,
    }  # fmt: skip


def test_choose_prices_each_model_in_its_own_tokens_and_labels_it():
    client, seen = _recording_client(None)
    r = client.post("/v1/messages", json=_body(1, system_chars=360_000))
    assert r.status_code == 200
    d = seen[-1]
    base = d.chosen.tokens
    assert 90_000 <= base.total <= 90_100 and base.estimated
    for c in d.candidates:
        m = BY[c.name]
        mine = model_tokens(m, c.tokens)
        expected = request_cost(m, mine.uncached_in, mine.cache_read, mine.cache_write,
                                1_000, cache_ttl=mine.cache_ttl, tokens_estimated=True)  # fmt: skip
        assert c.cost.usd == pytest.approx(expected.usd), c.name
        assert c.cost.tier == expected.tier
        assert tokenizer_note(m) in c.cost.basis
    # Haiku 5.5 counts the ~90,000 basis tokens as ~117,000 of its own: its higher tier.
    h55 = next(c for c in d.candidates if c.name == HAIKU55)
    assert h55.cost.tier == "over 100000 tokens"
    h45 = next(c for c in d.candidates if c.name == HAIKU45)
    assert h45.cost.tier == "standard"
    reason = r.headers["x-ecoroute-reason"]
    assert "Price basis (estimate)" in reason and "Haiku 4.5 basis" in reason
    assert f"{OPUS} tokenizer x1.3 the Haiku 4.5 basis" in reason
    assert reason.isascii() and SECRET not in reason
    step = next(s for s in d.steps if s.startswith("Costs are estimates"))
    assert TOKENIZER_BASIS in step and "its own tokens" in step


def test_gateway_compares_billed_cache_in_basis_tokens():
    # Turn 1 is written on Opus 5.6 and billed as 6,500 cache-write tokens (its own);
    # the system prompt is about 10,000 basis tokens. Turn 2 finds Opus warm for at most
    # 6,500 / 1.3 = 5,000 basis tokens, which it prices as 6,500 Opus cache reads.
    def upstream(request):
        body = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 6_500},
        })  # fmt: skip

    client, seen = _recording_client(upstream)
    assert client.post("/v1/messages", json=_body(1)).status_code == 200
    assert client.post("/v1/messages", json=_body(2)).status_code == 200
    d = seen[-1]
    opus = next(c for c in d.candidates if c.name == OPUS)
    assert d.model == OPUS and opus.warm_reads == 5_000
    assert model_tokens(BY[OPUS], opus.tokens).cache_read == 6_500
    assert SECRET.encode() not in repr(client.app.state.prompt_cache.snapshot()).encode()


@pytest.mark.parametrize(("model", "ratio"), [(HAIKU45, 1.0), (HAIKU55, RATIO), (OPUS, RATIO)])
def test_dry_run_count_tokens_is_scaled_to_the_target_model(model, ratio):
    body = {"model": model, "system": "s" * 4_000,
            "messages": [{"role": "user", "content": "q" * 36_000}]}  # fmt: skip
    r = asyncio.run(EchoMessagesBackend().send(BY[model], body, {},
                                               path="/v1/messages/count_tokens"))  # fmt: skip
    assert r.json() == {"input_tokens": round(10_000 * ratio)}
    client, _seen = _recording_client(None)
    via = client.post("/v1/messages/count_tokens", json=body)
    assert via.status_code == 200 and via.json() == {"input_tokens": round(10_000 * ratio)}


def test_every_cost_label_says_estimate_with_its_basis():
    names = [HAIKU45, OPUS, "gpt-6-luna"]
    d = Router([BY[n] for n in names]).decide("x" * 4_000, {n: 0.9 for n in names},
                                              classification=_cls())  # fmt: skip
    assert RequestTokens(1).method == f"characters / 4 ({TOKENIZER_BASIS} basis)"
    text = d.explain()
    assert "Costs are estimates, not measured" in text and TOKENIZER_BASIS in text
    assert "x1.0 where the ratio is unknown" in text
    for c in d.candidates:
        label = c.cost.label()
        assert label.split("(", 1)[1].startswith("estimate;"), c.name
        assert tokenizer_note(BY[c.name]) in label
    assert "tokenizer x1.0, the Haiku 4.5 basis itself" in tokenizer_note(BY[HAIKU45])
    assert "provider docs 2026-12-30" in tokenizer_note(BY[OPUS])
    assert (
        tokenizer_note(BY["gpt-6-luna"]) == "tokenizer ratio unknown for gpt-6-luna, counted x1.0"
    )
    assert "Price basis (estimate)" in d.steps[-1]
