"""Billed cost and the spending guard (task 4). Fake providers only: no network, no paid call."""

import asyncio
import json
import logging
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from ecoroute.m2.billing import (
    BilledCost,
    SpendCapError,
    SpendGuard,
    SpendStop,
    anthropic_cost,
    anthropic_worst_case,
    estimate_tokens,
    max_prices,
    openrouter_cost,
    openrouter_purchase_fee,
    openrouter_worst_case,
    usage_cost,
    validate_max_usd,
)

ROOT = Path(__file__).resolve().parent.parent
CATALOG = {m["name"]: m for m in yaml.safe_load(
    (ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))["models"]}  # fmt: skip
HAIKU, SONNET, OPUS = (CATALOG[n] for n in ("claude-haiku-5-5", "claude-sonnet-5-6",
                                            "claude-opus-5-6"))  # fmt: skip
# U3: https://openrouter.ai/google/gemini-4-carbon (2026-12-30): $4/M input, $20/M output;
# internal_reasoning 0.00002 $/token.
JUDGE = {"name": "google/gemini-4-carbon", "price_in_per_mtok": 4.0, "price_out_per_mtok": 20.0,
         "price_reasoning_per_mtok": 20.0, "prices_checked": "2026-12-30"}  # fmt: skip


# api/messages lists both usage fields without "optional"; a missing or null one is unconfirmed
# (billing.TIER_GEO_SOURCE), so every usage below that should be priced carries them.
STD = {"service_tier": "standard", "inference_geo": "global"}
WAIT_BOUND_S = 15.0


class _BoundedCondition(threading.Condition):
    """The guard's condition variable in these tests: a wait without a timeout fails after
    WAIT_BOUND_S instead of hanging, so a broken guard fails the test (main thread too)."""

    def wait(self, timeout=None):
        if timeout is not None:
            return super().wait(timeout)
        if not super().wait(WAIT_BOUND_S):
            raise AssertionError("SpendGuard.reserve() still waiting after the hard timeout")
        return True


@pytest.fixture(autouse=True)
def bounded_guard_waits(monkeypatch):
    init = SpendGuard.__init__

    def bounded_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._cond = _BoundedCondition(self._lock)

    monkeypatch.setattr(SpendGuard, "__init__", bounded_init)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)


def test_every_guard_in_these_tests_has_a_bounded_wait():
    g = SpendGuard(1.0)
    assert isinstance(g._cond, _BoundedCondition) and g._cond._lock is g._lock


# ---------------------------------------------------------------- billed cost


def test_anthropic_cost_is_usage_times_catalog_price():
    c = anthropic_cost(HAIKU, {"input_tokens": 1000, "output_tokens": 500, **STD})
    assert close(c.usd, (1000 * 0.10 + 500 * 0.50) / 1e6)
    assert c.usage.input_tokens == 1000 and c.usage_source == "anthropic.usage"
    assert c.flags == ()


def test_anthropic_cost_with_cache_reads_and_both_cache_lifetimes():
    usage = {"input_tokens": 100, "output_tokens": 200, "cache_read_input_tokens": 2000,
             "cache_creation_input_tokens": 400,
             "cache_creation": {"ephemeral_5m_input_tokens": 100,
                                "ephemeral_1h_input_tokens": 300}, **STD}  # fmt: skip
    c = anthropic_cost(SONNET, usage)
    want = (100 * 2.0 + 200 * 10.0 + 2000 * 0.10 + 100 * 2.50 + 300 * 4.00) / 1e6
    assert close(c.usd, want)
    assert c.usage.cache_creation_5m_input_tokens == 100
    assert c.usage.cache_creation_1h_input_tokens == 300


def test_haiku_long_context_tier_counts_cache_tokens():
    # 90k uncached + 20k cache reads = 110k > 100k: every token pays the higher tier.
    usage = {"input_tokens": 90_000, "output_tokens": 1000, "cache_read_input_tokens": 20_000,
             **STD}
    c = anthropic_cost(HAIKU, usage)
    assert close(c.usd, (90_000 * 0.50 + 1000 * 2.50 + 20_000 * 0.05) / 1e6)
    assert any("over 100000" in b for b in c.basis)


def test_cache_writes_without_ttl_breakdown_priced_at_1h_and_flagged():
    usage = {"input_tokens": 10, "output_tokens": 10, "cache_creation_input_tokens": 1000, **STD}
    c = anthropic_cost(OPUS, usage)
    assert close(c.usd, (10 * 4.0 + 10 * 20.0 + 1000 * 8.0) / 1e6)
    assert "cache_ttl_unknown_priced_1h" in c.flags


def test_raw_usage_is_kept_numbers_only():
    usage = {"input_tokens": 5, "output_tokens": 7, **STD,
             "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}}
    c = anthropic_cost(HAIKU, usage)
    assert c.raw_usage == {"input_tokens": 5, "output_tokens": 7, "cache_creation": {
        "ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}}  # fmt: skip


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": 3}, {"input_tokens": -1,
                                                                   "output_tokens": 2}])
def test_anthropic_missing_usage_has_no_cost(usage):
    c = anthropic_cost(HAIKU, usage)
    assert c.usd is None and not c.confirmed and c.flags


def test_openrouter_cost_is_usage_cost_and_cross_checked():
    usage = {"prompt_tokens": 1300, "completion_tokens": 600, "total_tokens": 1900,
             "prompt_tokens_details": {"cached_tokens": 300},
             "completion_tokens_details": {"reasoning_tokens": 100},
             "cost": (1000 * 4.0 + 300 * 0.20 + 600 * 20.0) / 1e6,
             "cost_details": {"upstream_inference_cost": None}}  # fmt: skip
    c = usage_cost("openrouter", usage, OPUS)
    assert c.usd == usage["cost"] and c.provider_cost_usd == usage["cost"]
    assert close(c.computed_usd, usage["cost"]) and "cost_mismatch" not in c.flags
    assert c.raw_usage["cost_details"] == {"upstream_inference_cost": None}
    assert c.usage.reasoning_tokens == 100 and c.usage.cache_read_input_tokens == 300
    off = openrouter_cost({**usage, "cost": usage["cost"] * 1.5}, OPUS)
    assert "cost_mismatch" in off.flags and off.usd == usage["cost"] * 1.5  # billed value kept


@pytest.mark.parametrize("cost", ["missing", None, "0.01", -1.0, float("nan"), True])
def test_openrouter_missing_cost_is_flagged(cost):
    usage = {"prompt_tokens": 10, "completion_tokens": 5}
    if cost != "missing":
        usage["cost"] = cost
    c = openrouter_cost(usage)
    assert c.usd is None and "missing_usage_cost" in c.flags


def test_openrouter_purchase_fee_is_an_overhead():
    assert openrouter_purchase_fee(5) == pytest.approx(0.80)  # "$5 ... charges $5.80 by card"
    assert openrouter_purchase_fee(100) == pytest.approx(5.50)
    assert openrouter_purchase_fee(0) == 0.0


# ---------------------------------------------------------------- worst case


def test_worst_cases():
    assert estimate_tokens("x" * 9) == 3
    w = anthropic_worst_case(OPUS, 101, 2048)
    assert w.input_tokens == 132  # ceil(101 x 1.3)
    assert close(w.usd, (132 * 4.0 + 2048 * 20.0) / 1e6) and "estimate" in w.label()
    assert anthropic_worst_case(OPUS, 101, 2048, estimated=False).input_tokens == 101
    j = openrouter_worst_case(JUDGE, 1400, 2000, reasoning_max_tokens=2000)
    assert close(j.usd, (1400 * 4.0 + 4000 * 20.0) / 1e6)
    with pytest.raises(TypeError):
        openrouter_worst_case(JUDGE, 1400, 2000)  # reasoning bound must be given
    auto = max_prices([HAIKU, SONNET, OPUS])
    assert auto["price_out_per_mtok"] == 20.0 and auto["tokens_per_estimate"] == 1.3
    a = openrouter_worst_case(auto, 100, 2048, reasoning_max_tokens=0)
    assert close(a.usd, (130 * 4.0 + 2048 * 20.0) / 1e6)


# ---------------------------------------------------------------- the cap


@pytest.mark.parametrize("bad", [None, "", "abc", float("nan"), float("inf"), 0, "0", -1,
                                 -0.01, True, [5]])
def test_cap_is_required_and_valid(bad):
    with pytest.raises(SpendCapError):
        SpendGuard(bad)
    with pytest.raises(SpendCapError):
        validate_max_usd(bad)


def test_cap_has_no_default():
    with pytest.raises(TypeError):
        SpendGuard()
    assert float(SpendGuard("12.5").cap) == 12.5


def test_exact_stop_at_cap():
    g = SpendGuard(1.0)
    g.reserve("a1", 0.4, provider="anthropic")
    g.reserve("a2", 0.6, provider="anthropic")  # equal to the cap: allowed
    assert g.summary()["committed_usd"] == 1.0
    with pytest.raises(SpendStop) as stop:
        g.reserve("a3", 0.000001, provider="anthropic")
    assert stop.value.summary["committed_usd"] == 1.0 and g.stopped
    with pytest.raises(SpendStop):  # stays stopped for every worker
        g.reserve("a4", 0.000001, provider="anthropic")
    g2 = SpendGuard(1.0)
    with pytest.raises(SpendStop):
        g2.reserve("b1", 1.000001, provider="anthropic")
    assert g2.summary()["committed_usd"] == 0.0


def test_settle_releases_the_unused_reservation():
    g = SpendGuard(1.0)
    r = g.reserve("a1", 0.9, provider="anthropic")
    g.settle(r, anthropic_cost(HAIKU, {"input_tokens": 1000, "output_tokens": 0, **STD}))
    s = g.summary()
    assert close(s["spent_usd"], 1e-4) and s["reserved_usd"] == 0
    g.reserve("a2", 0.9999, provider="anthropic")  # fits: 0.0001 + 0.9999 = 1.0


def test_duplicate_call_id_refused():
    g = SpendGuard(1.0)
    g.reserve("x", 0.1, provider="anthropic")
    with pytest.raises(ValueError):
        g.reserve("x", 0.1, provider="anthropic")


def test_billed_above_worst_case_is_flagged_and_stops_when_over_cap():
    g = SpendGuard(1.0)
    r = g.reserve("a1", 0.5, provider="anthropic")
    g.settle(r, 1.2)
    s = g.summary()
    assert s["spent_usd"] == 1.2 and g.stopped
    assert {"call_id": "a1", "flag": "billed_above_worst_case"} in s["flags"]


# ---------------------------------------------------------------- fake providers + harness


class Timeout(Exception):
    pass


class HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"http {status}")
        self.status = status


class FakeProvider:
    """Returns a usage dict, or raises the scripted errors in order."""

    def __init__(self, name, script=(), usage=None):
        self.name, self.script, self.calls = name, list(script), 0
        self.usage = usage or ({"input_tokens": 100, "output_tokens": 100, **STD}
                               if name == "anthropic" else
                               {"prompt_tokens": 100, "completion_tokens": 100, "cost": 0.002})

    def send(self):
        self.calls += 1
        if self.script:
            step = self.script.pop(0)
            if step == "timeout":
                raise Timeout()
            raise HTTPError(step)
        return dict(self.usage)


def call_with_retries(guard, provider, base_id, worst, role="answer", entry=HAIKU, retries=2):
    """What the task 9 harness does: one reservation per attempt, retries on 429/5xx/timeout."""
    for attempt in range(1, retries + 2):
        res = guard.reserve(f"{base_id}:a{attempt}", worst, provider=provider.name, role=role)
        try:
            usage = provider.send()
        except Timeout:
            guard.hold(res, "timeout")
            continue
        except HTTPError as e:
            guard.settle_error(res, e.status)
            continue
        guard.settle(res, usage_cost(provider.name, usage, entry))
        return attempt
    return None


def test_retries_each_reserved_and_counted():
    g = SpendGuard(10.0)
    p = FakeProvider("openrouter", script=[429, 503])
    assert call_with_retries(g, p, "item1", 0.01) == 3
    s = g.summary()
    assert s["attempts"] == 3 and p.calls == 3
    assert close(s["spent_usd"], 0.002)  # OpenRouter errors are not charged (flagged)
    flags = [f["flag"] for f in s["flags"]]
    assert flags.count("error_not_charged") == 2


def test_anthropic_error_stays_at_worst_case():
    g = SpendGuard(10.0)
    p = FakeProvider("anthropic", script=[529])
    assert call_with_retries(g, p, "item1", 0.5) == 2
    s = g.summary()
    assert s["held_usd"] == 0.5 and s["attempts"] == 2


def test_retry_that_would_cross_cap_is_refused():
    g = SpendGuard(0.25)
    p = FakeProvider("anthropic", script=["timeout", "timeout"])
    with pytest.raises(SpendStop):
        call_with_retries(g, p, "item1", 0.1)
    assert p.calls == 2  # the third attempt was never sent
    s = g.summary()
    assert s["attempts"] == 2 and s["held_usd"] == pytest.approx(0.2)


def test_timeout_held_at_worst_case_until_reconciled():
    g = SpendGuard(1.0)
    p = FakeProvider("anthropic", script=["timeout"])
    with pytest.raises(SpendStop):
        call_with_retries(g, p, "item1", 0.6, retries=1)  # attempt 2 cannot fit
    s = g.summary()
    assert s["held_usd"] == 0.6 and s["spent_usd"] == 0 and s["committed_usd"] == 0.6
    # Never released silently: settle, cancel and settle_error refuse a held attempt.
    for release in (lambda: g.settle("item1:a1", 0.0), lambda: g.cancel("item1:a1"),
                    lambda: g.settle_error("item1:a1", 500)):  # fmt: skip
        with pytest.raises(ValueError):
            release()
    with pytest.raises(ValueError):
        g.reconcile("item1:a1", BilledCost("anthropic", None, {}, None, "anthropic.usage"))
    assert g.summary()["held_usd"] == 0.6
    g.reconcile("item1:a1", 0.0001)
    s = g.summary()
    assert s["held_usd"] == 0 and s["spent_usd"] == 0.0001


def test_openrouter_missing_usage_cost_is_worst_case_flagged_and_stops():
    g = SpendGuard(10.0, openrouter_fee_rate=0.0, openrouter_fee_min_usd=0.0)
    p = FakeProvider("openrouter", usage={"prompt_tokens": 10, "completion_tokens": 10})
    call_with_retries(g, p, "judge1", 0.05, role="judge", entry=None)
    s = g.summary()
    assert s["held_usd"] == 0.05 and g.stopped
    assert {"call_id": "judge1:a1", "flag": "missing_usage_cost"} in s["flags"]
    with pytest.raises(SpendStop):
        g.reserve("next", 0.01, provider="anthropic")


def test_judge_and_openrouter_calls_counted_with_fee_overhead():
    g = SpendGuard(2.0)
    g.settle(g.reserve("ans:a1", 0.05, provider="anthropic"), 0.01)
    g.settle(g.reserve("auto:a1", 0.05, provider="openrouter"), 0.02)
    j = openrouter_worst_case(JUDGE, 1400, 2000, reasoning_max_tokens=2000)
    g.settle(g.reserve("judge:a1", j, provider="openrouter", role="judge"),
             openrouter_cost({"prompt_tokens": 1400, "completion_tokens": 700, "cost": 0.0196}))
    s = g.summary()
    assert close(s["spent_usd"], 0.01 + 0.02 + 0.0196)  # per-request costs: no fee inside
    assert close(s["by_role_usd"]["judge"], 0.0196)
    assert close(s["openrouter_usd"], 0.0396)
    assert s["openrouter_fee_overhead_usd"] == pytest.approx(0.80)  # $0.80 minimum
    assert "estimate" in s["openrouter_fee_overhead_label"]
    assert s["committed_usd"] == pytest.approx(0.01 + 0.0396 + 0.80)
    # The fee counts against the cap: 0.30 more of OpenRouter fits, 0.90 more does not.
    g.reserve("auto:a2", 0.30, provider="openrouter")
    with pytest.raises(SpendStop):
        g.reserve("auto:a3", 0.90, provider="openrouter")


def test_fee_rate_above_minimum():
    g = SpendGuard(100.0)
    g.settle(g.reserve("o1", 50.0, provider="openrouter"), 40.0)
    assert g.summary()["openrouter_fee_overhead_usd"] == pytest.approx(2.2)
    assert g.summary()["committed_usd"] == pytest.approx(42.2)


# ---------------------------------------------------------------- parallel calls


def _check_peak(g):
    s = g.summary()
    assert g.peak_committed_usd <= float(g.cap) + 1e-12
    assert s["committed_usd"] <= float(g.cap) + 1e-12
    return s


@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
def test_threads_never_overshoot_cap(provider):
    cap = 0.5
    g = SpendGuard(cap, openrouter_fee_min_usd=0.0)
    rng = random.Random(20261230)
    jobs = [(f"i{n}", rng.choice([0.007, 0.011, 0.013]), rng.random()) for n in range(600)]
    seen = []
    done = threading.Event()

    def monitor():
        while not done.is_set():
            seen.append(g.summary()["committed_usd"])

    def work(job):
        cid, worst, frac = job
        try:
            r = g.reserve(cid, worst, provider=provider)
        except SpendStop:
            return "stop"
        time.sleep(0.0005)
        if frac < 0.1:
            g.hold(r, "timeout")
        else:
            g.settle(r, round(worst * frac, 9))
        return "ok"

    t = threading.Thread(target=monitor)
    t.start()
    with ThreadPoolExecutor(max_workers=32) as ex:
        out = list(ex.map(work, jobs))
    done.set()
    t.join()
    s = _check_peak(g)
    assert "stop" in out and "ok" in out  # the cap did bind
    assert max(seen) <= cap + 1e-12
    assert s["reserved_usd"] == 0


def test_asyncio_tasks_never_overshoot_cap():
    cap = 0.3
    g = SpendGuard(cap)
    rng = random.Random(7)

    async def work(n):
        worst = rng.choice([0.004, 0.009])
        try:
            r = g.reserve(f"t{n}", worst, provider="anthropic")
        except SpendStop:
            return "stop"
        await asyncio.sleep(rng.random() / 1000)
        if n % 9 == 0:
            g.hold(r, "timeout")
        else:
            g.settle(r, worst / 2)
        return "ok"

    async def main():
        return await asyncio.gather(*(work(n) for n in range(500)))

    out = asyncio.run(main())
    _check_peak(g)
    assert "stop" in out and "ok" in out


# ---------------------------------------------------------------- state file and resume


def test_resume_continues_from_spent_and_cannot_raise_cap(tmp_path):
    path = tmp_path / "guard.json"
    g = SpendGuard(1.0, path)
    g.settle(g.reserve("a1", 0.5, provider="anthropic"), 0.4)
    g.hold(g.reserve("a2", 0.2, provider="anthropic"), "timeout")
    g.reserve("a3", 0.1, provider="anthropic")  # in flight when the process ends
    del g

    with pytest.raises(SpendCapError):
        SpendGuard(5.0, path)  # a resumed run cannot raise its cap
    with pytest.raises(SpendCapError):
        SpendGuard(None, path)
    g = SpendGuard(1.0, path)
    s = g.summary()
    assert s["spent_usd"] == 0.4 and s["held_usd"] == pytest.approx(0.3)
    assert {"call_id": "a3", "flag": "in_flight_at_resume"} in s["flags"]
    g.reserve("a4", 0.3, provider="anthropic")  # exactly the cap
    with pytest.raises(SpendStop):
        g.reserve("a5", 0.000001, provider="anthropic")
    g.reconcile("a2", 0.0)  # confirmed later: the held amount is released
    assert SpendGuard(0.9, path).summary()["committed_usd"] == pytest.approx(0.8)  # lower: ok
    with pytest.raises(SpendCapError):
        SpendGuard(0.9, path, openrouter_fee_rate=0.0)


def test_corrupt_state_file_refused(tmp_path):
    path = tmp_path / "guard.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(SpendCapError):
        SpendGuard(1.0, path)
    path.write_text(json.dumps({"version": 1, "max_usd": "0", "entries": {}}), encoding="utf-8")
    with pytest.raises(SpendCapError):
        SpendGuard(1.0, path)


# ---------------------------------------------------------------- rule 3


def test_no_key_or_prompt_in_logs_or_state(tmp_path, caplog):
    key = "sk-ant-api03-MARKERKEY1234567890"
    prompt = "MARKERPROMPT what is the capital of France?"
    path = tmp_path / "guard.json"
    caplog.set_level(logging.DEBUG)
    g = SpendGuard(0.02, path)

    class Echo(FakeProvider):
        def send(self):
            assert key and prompt  # the provider has both; the guard never sees them
            u = super().send()
            u["echo"] = prompt  # a text field in usage must not be kept
            u["auth"] = {"key": key}
            return u

    p = Echo("anthropic")
    worst = anthropic_worst_case(HAIKU, estimate_tokens(prompt), 2048)
    call_with_retries(g, p, "item1", worst.usd)
    c = anthropic_cost(HAIKU, {"input_tokens": 1, "output_tokens": 1, "echo": prompt, **STD})
    assert "echo" not in c.raw_usage
    with pytest.raises(SpendStop):
        for n in range(1000):
            call_with_retries(g, Echo("anthropic", script=["timeout", 500]), f"x{n}", worst.usd)
    text = path.read_text(encoding="utf-8") + caplog.text + json.dumps(g.summary())
    assert caplog.text  # the stop was logged
    for marker in ("MARKERKEY", "MARKERPROMPT", key, prompt):
        assert marker not in text
    with pytest.raises(ValueError):
        g.reserve(prompt, 0.001, provider="anthropic")  # call ids cannot carry text


# ---------------------------------------------------------------- task 19: thinking, refusals


def test_thinking_tokens_are_kept_as_reasoning_tokens_inside_output():
    usage = {"input_tokens": 100, "output_tokens": 505, **STD,
             "output_tokens_details": {"thinking_tokens": 163}}  # fmt: skip
    c = anthropic_cost(SONNET, usage)
    assert c.usage.reasoning_tokens == 163 and c.usage.output_tokens == 505
    assert close(c.usd, (100 * 2.0 + 505 * 10.0) / 1e6)  # thinking is inside output_tokens
    assert c.raw_usage["output_tokens_details"] == {"thinking_tokens": 163}
    plain = anthropic_cost(SONNET, {"input_tokens": 1, "output_tokens": 2, **STD})
    assert plain.usage.reasoning_tokens == 0
    for bad in (-1, "7", True, 506):
        b = anthropic_cost(SONNET, {**usage, "output_tokens_details": {"thinking_tokens": bad}})
        assert b.usage.reasoning_tokens == 0 and "invalid_thinking_tokens" in b.flags
        assert close(b.usd, c.usd)  # billed output is unchanged


USAGE_R = {"input_tokens": 1000, "output_tokens": 40, **STD}
FULL_R = (1000 * 0.10 + 40 * 0.50) / 1e6  # Haiku 5.5

# (category, content blocks before the refusal, billed, unknown category flagged)
REFUSAL_TABLE = [
    ("cyber", 0, False, False),
    ("cryptanalysis", 0, False, False),
    ("general_harms", 0, False, False),
    (None, 0, False, False),  # a null category
    ("bio", 0, True, False),
    ("frontier_llm", 0, True, False),
    ("reasoning_extraction", 0, True, False),
    ("cyber", 2, True, False),  # partway through: billed in any category
    ("general_harms", 1, True, False),
    (None, 1, True, False),
    ("bio", 3, True, False),
    ("a_new_category", 0, True, True),  # "The billed categories can change": billed, flagged
    ("a_new_category", 1, True, True),
    (["MARKER", "list"], 0, True, True),
]


@pytest.mark.parametrize("category, blocks, billed, unknown", REFUSAL_TABLE)
def test_refusal_billing_table(category, blocks, billed, unknown):
    c = anthropic_cost(HAIKU, USAGE_R, stop_reason="refusal", refusal_category=category,
                       output_blocks=blocks)  # fmt: skip
    assert c.confirmed and c.usage.input_tokens == 1000  # usage is reported either way
    assert close(c.usd, FULL_R if billed else 0.0)
    assert ("refusal_billed" in c.flags) == billed
    assert ("refusal_not_billed" in c.flags) == (not billed)
    assert ("refusal_category_unknown" in c.flags) == unknown
    assert any("refusals-and-fallback/pricing" in b for b in c.basis)
    assert "MARKER" not in "".join(c.basis) and "a_new_category" not in "".join(c.basis)
    via = usage_cost("anthropic", USAGE_R, HAIKU, stop_reason="refusal",
                     refusal_category=category, output_blocks=blocks)  # fmt: skip
    assert via.usd == c.usd and via.flags == c.flags


def test_refusal_with_unknown_output_is_billed_and_flagged():
    c = anthropic_cost(HAIKU, USAGE_R, stop_reason="refusal", refusal_category="cyber")
    assert close(c.usd, FULL_R) and "refusal_output_unknown" in c.flags


def test_refusal_arguments_ignored_unless_stop_reason_is_refusal():
    c = anthropic_cost(HAIKU, USAGE_R, stop_reason="end_turn", refusal_category="cyber",
                       output_blocks=0)  # fmt: skip
    assert close(c.usd, FULL_R) and not any(f.startswith("refusal") for f in c.flags)


def test_refusal_pricing_quote_is_in_the_source():
    src = (ROOT / "src" / "ecoroute" / "m2" / "billing.py").read_text(encoding="utf-8")
    for quote in ("Before any output, in `cyber`, `cryptanalysis`, or `general_harms` | No",
                  "Before any output, with a `null` category | No",
                  "Before any output, in `bio`, `frontier_llm`, or `reasoning_extraction` | Yes",
                  "A refusal reports its tokens in `usage` whether or not it's billed"):  # fmt: skip
        assert quote in src


# ---------------------------------------------------------------- task 19: tier and geo


@pytest.mark.parametrize("extra, flag", [
    ({"service_tier": "priority"}, "service_tier_not_standard"),
    ({"service_tier": "batch"}, "service_tier_not_standard"),
    ({"service_tier": 1}, "service_tier_not_standard"),
    ({"inference_geo": "us"}, "inference_geo_not_global"),
    ({"inference_geo": "eu"}, "inference_geo_not_global"),
    ({"service_tier": "priority", "inference_geo": "us"}, "inference_geo_not_global"),
    # Review fix: null has no documented meaning (api/messages types both fields "or null"), and
    # a workspace's default_inference_geo can be a geo other than global: null is unconfirmed.
    ({"service_tier": None}, "service_tier_null"),
    ({"inference_geo": None}, "inference_geo_null"),
    ({"service_tier": None, "inference_geo": None}, "inference_geo_null"),
    # The docs never say a missing field means standard or global: missing is unconfirmed too.
    ({"service_tier": "<drop>"}, "service_tier_missing"),
    ({"inference_geo": "<drop>"}, "inference_geo_missing"),
    ({"service_tier": "<drop>", "inference_geo": "<drop>"}, "service_tier_missing"),
])  # fmt: skip
def test_tier_or_geo_not_standard_global_is_unconfirmed_and_stops(extra, flag):
    usage = {**USAGE_R, **extra}
    usage = {k: v for k, v in usage.items() if v != "<drop>"}
    c = anthropic_cost(HAIKU, usage)
    assert c.usd is None and not c.confirmed and flag in c.flags
    assert c.usage is not None and c.usage.input_tokens == 1000  # usage recorded, not priced
    # A refusal that would be free is still unconfirmed: the tier or geo decides first.
    r = anthropic_cost(HAIKU, usage, stop_reason="refusal", refusal_category="cyber",
                       output_blocks=0)  # fmt: skip
    assert r.usd is None
    g = SpendGuard(1.0)
    g.settle(g.reserve("a1", 0.01, provider="anthropic"), c)
    s = g.summary()
    assert g.stopped and s["held_usd"] == 0.01
    assert {"call_id": "a1", "flag": flag} in s["flags"]
    with pytest.raises(SpendStop):
        g.reserve("a2", 0.001, provider="anthropic")


def test_standard_tier_and_global_geo_are_priced():
    assert USAGE_R["service_tier"] == "standard" and USAGE_R["inference_geo"] == "global"
    c = anthropic_cost(HAIKU, USAGE_R)
    assert close(c.usd, FULL_R) and c.flags == ()


def test_tier_geo_docs_are_cited_in_the_source():
    src = (ROOT / "src" / "ecoroute" / "m2" / "billing.py").read_text(encoding="utf-8")
    for quote in ('`service_tier: "standard" or "priority" or "batch" or null`',
                  "`inference_geo: string or null`",
                  "If not specified, the workspace's `default_inference_geo` is used",
                  "https://platform.claude.com/docs/en/api/messages"):  # fmt: skip
        assert quote in src


# ---------------------------------------------------------------- task 19: worst-case basis


def test_worst_case_basis_states_thinking_and_auto_reasoning_inside_max_tokens():
    w = anthropic_worst_case(OPUS, 100, 16_000)
    assert "thinking inside max_tokens" in w.label() and "Output limit" in w.label()
    assert w.output_tokens == 16_000  # no thinking budget on top
    auto = openrouter_worst_case(max_prices([HAIKU, SONNET, OPUS]), 100, 16_000,
                                 reasoning_max_tokens=0)  # fmt: skip
    assert "reasoning inside max_tokens" in auto.label()
    assert "openrouter.ai/docs/api/reference/parameters" in auto.label()
    j = openrouter_worst_case(JUDGE, 1400, 2000, reasoning_max_tokens=2000)
    assert "reasoning inside max_tokens" not in j.label()  # the judge's bound is on top


# ---------------------------------------------------------------- task 19: preflight record

KEY = {"protocol": "a" * 64, "config": "b" * 64, "catalog": "c" * 64, "bodies": "d" * 64}
PROBES = {
    "claude-haiku-5-5": {"input_tokens": 1040, "output_tokens": 210, "thinking_tokens": 80,
                         "cost_usd": 0.000209, "served_model": "claude-haiku-5-5"},
    "openrouter/auto": {"input_tokens": 1100, "output_tokens": 300, "thinking_tokens": 0,
                        "cost_usd": 0.0071, "served_model": "anthropic/claude-sonnet-5.6"},
    "judge": {"input_tokens": 400, "output_tokens": 900, "thinking_tokens": 700,
              "cost_usd": 0.0196, "served_model": None},
}  # fmt: skip
PREFLIGHT = {"key": KEY, "date": "2026-12-31", "probes": PROBES}


def test_preflight_record_round_trip(tmp_path):
    path = tmp_path / "guard.json"
    g = SpendGuard(1.0, path)
    assert g.preflight() is None and not g.preflight_passed(KEY)
    g.settle(g.reserve("pf:a1", 0.05, provider="anthropic"), 0.000209)
    stored = g.record_preflight(PREFLIGHT)
    assert stored == {**PREFLIGHT, "invalidated": None}
    assert g.preflight_passed(KEY) and not g.preflight_passed({**KEY, "config": "e" * 64})
    out = g.preflight()
    out["probes"]["judge"]["cost_usd"] = 0  # a copy: the guard's record is unchanged
    assert g.preflight() == stored
    del g
    g2 = SpendGuard(1.0, path)  # kept on reload, with what was spent
    assert g2.preflight() == stored and g2.preflight_passed(KEY)
    assert g2.summary()["spent_usd"] == pytest.approx(0.000209)
    with pytest.raises(SpendCapError):
        SpendGuard(1.5, path)  # the cap still can only be lowered
    g3 = SpendGuard(0.5, path)
    assert g3.preflight() == stored
    with pytest.raises(SpendCapError):
        SpendGuard(1.0, path)  # lowered once: the old cap cannot come back
    assert json.loads(path.read_text(encoding="utf-8"))["preflight"] == stored


_DEL = object()


def _corrupt(**change):
    rec = json.loads(json.dumps(PREFLIGHT))
    for k, v in change.items():
        if v is _DEL:
            del rec[k]
        else:
            rec[k] = v
    return rec


BAD_PREFLIGHTS = [
    "not a mapping",
    _corrupt(key={}),
    _corrupt(key={"protocol": "A" * 64}),  # not lowercase hex
    _corrupt(key={"protocol": "a" * 63}),
    _corrupt(key={"Bad Name": "a" * 64}),
    _corrupt(key=_DEL),
    _corrupt(date="2026-13-01"),
    _corrupt(date="31.12.2026"),
    _corrupt(date=20261231),
    _corrupt(probes={}),
    _corrupt(probes={"judge": {**PROBES["judge"], "input_tokens": -1}}),
    _corrupt(probes={"judge": {**PROBES["judge"], "output_tokens": 1.5}}),
    _corrupt(probes={"judge": {**PROBES["judge"], "thinking_tokens": True}}),
    _corrupt(probes={"judge": {k: v for k, v in PROBES["judge"].items() if k != "cost_usd"}}),
    _corrupt(probes={"judge": {**PROBES["judge"], "cost_usd": float("nan")}}),
    _corrupt(probes={"judge": {**PROBES["judge"], "cost_usd": -0.01}}),
    _corrupt(probes={"judge": {**PROBES["judge"], "served_model": "has spaces in it"}}),
    _corrupt(probes={"judge": {**PROBES["judge"], "answer": "MARKERTEXT"}}),  # no text field
    _corrupt(probes={"a prompt as a name": PROBES["judge"]}),
    _corrupt(prompt="MARKERTEXT"),
    _corrupt(invalidated="Not A Code"),
]


@pytest.mark.parametrize("bad", BAD_PREFLIGHTS)
def test_corrupt_preflight_record_refused(tmp_path, bad):
    path = tmp_path / "guard.json"
    g = SpendGuard(1.0, path)
    with pytest.raises(SpendCapError):
        g.record_preflight(bad)
    assert g.preflight() is None
    del g
    data = json.loads(path.read_text(encoding="utf-8"))
    data["preflight"] = bad
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SpendCapError):
        SpendGuard(1.0, path)  # a hand-edited state file is refused too


def test_record_preflight_refuses_an_invalidated_record():
    with pytest.raises(SpendCapError):
        SpendGuard(1.0).record_preflight({**PREFLIGHT, "invalidated": "http_400"})


def test_preflight_invalidation_persisted(tmp_path):
    path = tmp_path / "guard.json"
    g = SpendGuard(1.0, path)
    assert g.invalidate_preflight("http_400") is False  # nothing to invalidate
    g.record_preflight(PREFLIGHT)
    with pytest.raises(ValueError):
        g.invalidate_preflight("a message with spaces")
    assert g.invalidate_preflight("http_400") is True
    assert g.invalidate_preflight("http_404") is True  # the first code is kept
    assert g.preflight()["invalidated"] == "http_400" and not g.preflight_passed(KEY)
    del g
    g2 = SpendGuard(1.0, path)
    assert g2.preflight()["invalidated"] == "http_400" and not g2.preflight_passed(KEY)
    g2.record_preflight(PREFLIGHT)  # a new passing preflight replaces it
    assert SpendGuard(1.0, path).preflight_passed(KEY)


def test_state_file_without_preflight_still_loads(tmp_path):
    path = tmp_path / "guard.json"
    SpendGuard(1.0, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["preflight"]  # a state file written before task 19
    path.write_text(json.dumps(data), encoding="utf-8")
    assert SpendGuard(1.0, path).preflight() is None


# ---------------------------------------------------------------- task 19: the guard waits

HARD_TIMEOUT_S = 20.0


def _start(fn, *args):
    """Run fn(*args) in a daemon thread; its result or exception goes to the returned box."""
    box = {}

    def run():
        try:
            box["value"] = fn(*args)
        except BaseException as err:  # noqa: BLE001 - checked by the test
            box["error"] = err

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def _until(cond, timeout=HARD_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


def _join(t, timeout=HARD_TIMEOUT_S):
    t.join(timeout)
    assert not t.is_alive(), "deadlock: thread still blocked after the hard timeout"


def _reserved_elsewhere(g, cid, worst, provider="anthropic"):
    """Reserve in another thread, which then ends: the reservation stays in flight."""
    t, box = _start(lambda: g.reserve(cid, worst, provider=provider))
    _join(t)
    return box["value"]


def test_reservation_blocked_only_by_in_flight_waits_then_fits():
    g = SpendGuard(1.0)
    r1 = _reserved_elsewhere(g, "a1", 0.6)
    t2, b2 = _start(lambda: g.reserve("b1", 0.6, provider="anthropic"))
    _until(lambda: g.waiting == 1)  # blocked: 0.6 + 0.6 > 1.0, but only because of a1
    assert t2.is_alive() and not g.stopped and g.status_of("b1") is None
    g.settle(r1, 0.1)
    _join(t2)
    assert "error" not in b2 and g.status_of("b1") == "reserved"
    assert g.summary()["committed_usd"] == pytest.approx(0.7) and g.peak_committed_usd <= 1.0


@pytest.mark.parametrize("release", ["settle", "cancel", "settle_error_openrouter"])
def test_waiter_wakes_on_every_release(release):
    g = SpendGuard(1.0, openrouter_fee_rate=0.0, openrouter_fee_min_usd=0.0)
    provider = "openrouter" if release == "settle_error_openrouter" else "anthropic"
    _reserved_elsewhere(g, "a1", 0.6, provider)
    t2, b2 = _start(lambda: g.reserve("b1", 0.6, provider="anthropic"))
    _until(lambda: g.waiting == 1)
    {"settle": lambda: g.settle("a1", 0.0), "cancel": lambda: g.cancel("a1"),
     "settle_error_openrouter": lambda: g.settle_error("a1", 503)}[release]()  # fmt: skip
    _join(t2)
    assert "value" in b2 and g.summary()["committed_usd"] == pytest.approx(0.6)


def test_settled_plus_held_plus_worst_over_cap_stops_at_once_despite_in_flight():
    g = SpendGuard(1.0)
    g.settle(g.reserve("s1", 0.3, provider="anthropic"), 0.3)
    g.hold(g.reserve("h1", 0.3, provider="anthropic"), "timeout")
    _reserved_elsewhere(g, "f1", 0.2)  # in flight, owned by another thread
    t0 = time.monotonic()
    with pytest.raises(SpendStop) as stop:
        g.reserve("x1", 0.41, provider="anthropic")  # 0.3 + 0.3 + 0.41 > 1.0: no waiting
    assert time.monotonic() - t0 < 1.0 and g.waiting == 0
    assert "settled and held costs alone" in stop.value.reason and g.stopped


def test_settled_plus_held_plus_worst_equal_to_cap_waits():
    g = SpendGuard(1.0)
    g.hold(g.reserve("h1", 0.4, provider="anthropic"), "timeout")
    r = _reserved_elsewhere(g, "f1", 0.2)
    t2, b2 = _start(lambda: g.reserve("x1", 0.6, provider="anthropic"))  # 0.4 + 0.6 = cap
    _until(lambda: g.waiting == 1)
    g.settle(r, 0.0)
    _join(t2)
    assert "value" in b2 and g.summary()["committed_usd"] == pytest.approx(1.0)


def test_waiter_stops_when_the_in_flight_one_is_held():
    g = SpendGuard(1.0)
    r1 = _reserved_elsewhere(g, "a1", 0.5)
    t2, b2 = _start(lambda: g.reserve("b1", 0.6, provider="anthropic"))
    _until(lambda: g.waiting == 1)  # 0.6 fits once a1 settles...
    g.hold(r1, "timeout")  # ...but a1 timed out: held 0.5 + 0.6 > 1.0
    _join(t2)
    assert isinstance(b2["error"], SpendStop) and g.status_of("b1") is None


def test_waiter_stops_when_another_worker_stops_the_guard():
    g = SpendGuard(1.0)
    _reserved_elsewhere(g, "a1", 0.5)
    t2, b2 = _start(lambda: g.reserve("b1", 0.6, provider="anthropic"))
    _until(lambda: g.waiting == 1)
    _reserved_elsewhere(g, "c1", 0.2)  # fits: 0.5 + 0.2
    g.settle("c1", BilledCost("anthropic", None, {}, None, "anthropic.usage",
                              flags=("missing_usage",)))  # fmt: skip
    _join(t2)  # unconfirmed cost: the guard stops, and so does every waiter
    assert isinstance(b2["error"], SpendStop)


def test_nothing_in_flight_decides_at_once():
    g = SpendGuard(1.0)
    r = g.reserve("a1", 0.6, provider="anthropic")  # in flight, but owned by this thread
    t0 = time.monotonic()
    with pytest.raises(SpendStop) as stop:
        g.reserve("b1", 0.6, provider="anthropic")  # waiting would deadlock: stop now
    assert time.monotonic() - t0 < 1.0 and "no reservation in flight" in stop.value.reason
    assert g.status_of(r.call_id) == "reserved"


def test_all_threads_waiting_on_each_other_do_not_deadlock():
    # Each worker holds a reservation and asks for a second one that cannot fit until another
    # worker's first one settles: nobody can settle, so every one of them must stop, not hang.
    g = SpendGuard(1.0)
    barrier = threading.Barrier(4, timeout=HARD_TIMEOUT_S)

    def worker(n):
        g.reserve(f"first{n}", 0.2, provider="anthropic")
        barrier.wait()
        return g.reserve(f"second{n}", 0.3, provider="anthropic")

    started = [_start(worker, n) for n in range(4)]
    for t, _ in started:
        _join(t)
    assert all(isinstance(b.get("error"), SpendStop) for _, b in started)



# ------------------------------------------------- CI fix: owners are not reusable thread ids


@pytest.fixture
def reused_thread_ids(monkeypatch):
    """Every thread reports the same thread id to the guard, as Linux can when a thread has
    ended and a new one starts: the guard must not take the new thread for the old one."""
    import types

    from ecoroute.m2 import billing

    fake = types.SimpleNamespace(**{k: getattr(threading, k) for k in dir(threading)
                                    if not k.startswith("__")})  # fmt: skip
    fake.get_ident = lambda: 4242
    monkeypatch.setattr(billing, "threading", fake)


def test_waiter_with_the_id_of_an_ended_reserving_thread_still_waits(reused_thread_ids):
    g = SpendGuard(1.0)
    r1 = _reserved_elsewhere(g, "a1", 0.6)  # that thread has ended; its id is free again
    t2, b2 = _start(lambda: g.reserve("b1", 0.6, provider="anthropic"))
    _until(lambda: g.waiting == 1 or not t2.is_alive())
    assert "error" not in b2 and not g.stopped  # old code: "no reservation in flight" stop
    g.settle(r1, 0.1)
    _join(t2)
    assert "value" in b2 and g.status_of("b1") == "reserved"


def test_same_thread_still_decides_at_once_with_reused_ids(reused_thread_ids):
    g = SpendGuard(1.0)
    g.reserve("a1", 0.6, provider="anthropic")
    with pytest.raises(SpendStop) as stop:
        g.reserve("b1", 0.6, provider="anthropic")
    assert "no reservation in flight" in stop.value.reason


def test_threads_waiting_on_each_other_do_not_deadlock_with_reused_ids(reused_thread_ids):
    test_all_threads_waiting_on_each_other_do_not_deadlock()

@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
def test_parallel_workers_wait_and_never_exceed_the_cap(provider):
    # The dry run's shape: worst cases far above what is billed, many workers, a small cap.
    cap = 1.0
    g = SpendGuard(cap, openrouter_fee_rate=0.0, openrouter_fee_min_usd=0.0)
    rng = random.Random(20261231)
    jobs = [(f"w{n}", rng.choice([0.11, 0.29, 0.43]), rng.random()) for n in range(400)]
    seen, done = [], threading.Event()

    def monitor():
        while not done.is_set():
            seen.append(g.summary()["committed_usd"])
            time.sleep(0.0005)

    def work(chunk):
        for cid, worst, frac in chunk:
            r = g.reserve(cid, worst, provider=provider)
            time.sleep(0)  # let the other workers run while this one is in flight
            g.settle(r, round(worst * frac / 1000, 9))  # billed far below the worst case
        return len(chunk)

    m, _ = _start(monitor)
    workers = [_start(work, jobs[i::16]) for i in range(16)]
    for t, _ in workers:
        _join(t)
    done.set()
    _join(m)
    assert all("error" not in b for _, b in workers)  # nobody stopped: they waited
    assert sum(b["value"] for _, b in workers) == 400
    s = _check_peak(g)
    assert max(seen) <= cap + 1e-12 and s["reserved_usd"] == 0 and not g.stopped
    assert s["attempts"] == 400


def test_parallel_workers_stop_once_settled_and_held_fill_the_cap():
    g = SpendGuard(0.5)
    rng = random.Random(5)
    jobs = [(f"p{n}", rng.choice([0.03, 0.07]), rng.random()) for n in range(300)]
    out, lock = [], threading.Lock()

    def work(chunk):
        for cid, worst, frac in chunk:
            try:
                r = g.reserve(cid, worst, provider="anthropic")
            except SpendStop:
                with lock:
                    out.append("stop")
                return
            time.sleep(0.0002)
            if frac < 0.2:
                g.hold(r, "timeout")
            else:
                g.settle(r, round(worst * frac, 9))
            with lock:
                out.append("ok")

    workers = [_start(work, jobs[i::12]) for i in range(12)]
    for t, _ in workers:
        _join(t)
    s = _check_peak(g)
    assert "ok" in out and g.stopped and s["reserved_usd"] == 0
    assert out.count("stop") == 12  # every worker ended on the stop, none hung


# ---------------------------------------------------------------- review fix: stop() wakes waiters


def test_without_a_stop_the_waiter_gets_the_room_a_settle_frees():
    # The reviewer's scenario without stop(): this is what a hard stop must prevent.
    g = SpendGuard(1.0)
    a = _reserved_elsewhere(g, "a1", 0.6)
    t, box = _start(lambda: g.reserve("b1", 0.6, provider="anthropic"))
    _until(lambda: g.waiting == 1)
    g.settle(a, 0.01)
    _join(t)
    assert "value" in box and g.status_of("b1") == "reserved"


@pytest.mark.parametrize("release", ["settle", "settle_error_openrouter", "cancel"])
def test_stop_before_the_settle_wakes_the_waiter_without_a_reservation(release):
    # A reserves 0.6 of 1.0, B waits on 0.6, a hard stop, then A settles at 0.01 (or is
    # cancelled): B must raise SpendStop and never hold a reservation.
    g = SpendGuard(1.0, openrouter_fee_rate=0.0, openrouter_fee_min_usd=0.0)
    provider = "openrouter" if release == "settle_error_openrouter" else "anthropic"
    a = _reserved_elsewhere(g, "a1", 0.6, provider)
    t, box = _start(lambda: g.reserve("b1", 0.6, provider="anthropic"))
    _until(lambda: g.waiting == 1)
    assert g.stop("hard stop: judge_reasoning_over_bound") == (
        "hard stop: judge_reasoning_over_bound")  # fmt: skip
    {"settle": lambda: g.settle(a, 0.01), "cancel": lambda: g.cancel(a),
     "settle_error_openrouter": lambda: g.settle_error(a, 400)}[release]()  # fmt: skip
    _join(t)
    assert isinstance(box.get("error"), SpendStop) and "value" not in box
    assert box["error"].reason == "hard stop: judge_reasoning_over_bound"
    assert g.status_of("b1") is None and g.waiting == 0
    assert g.summary()["reserved_usd"] == 0 and g.stopped.startswith("hard stop")


def test_stop_wakes_every_waiter_at_once():
    g = SpendGuard(1.0)
    _reserved_elsewhere(g, "a1", 0.9)
    waiters = [_start(lambda n=n: g.reserve(f"w{n}", 0.2, provider="anthropic"))
               for n in range(4)]  # fmt: skip
    _until(lambda: g.waiting == 4)
    t0 = time.monotonic()
    g.stop("hard stop: request_refused")  # nothing settles: the stop alone must wake them
    for t, _ in waiters:
        _join(t)
    assert time.monotonic() - t0 < WAIT_BOUND_S
    assert all(isinstance(b.get("error"), SpendStop) for _, b in waiters)
    assert all(g.status_of(f"w{n}") is None for n in range(4))


def test_after_stop_every_reserve_refuses_and_settling_still_works():
    g = SpendGuard(1.0)
    r = g.reserve("a1", 0.1, provider="anthropic")
    g.stop("hard stop: http_400")
    g.stop("hard stop: later")  # the first reason is kept
    assert g.stopped == "hard stop: http_400"
    with pytest.raises(SpendStop) as stop:
        g.reserve("a2", 0.001, provider="anthropic")
    assert stop.value.reason == "hard stop: http_400"
    assert g.settle(r, 0.05) == 0.05 and g.summary()["spent_usd"] == 0.05


@pytest.mark.parametrize("bad", ["", "x" * 201, "line\nbreak", "PROMPT: tell me {secret}", None, 5])
def test_stop_reason_is_a_short_code(bad):
    g = SpendGuard(1.0)
    with pytest.raises(ValueError):
        g.stop(bad)
    assert g.stopped is None
