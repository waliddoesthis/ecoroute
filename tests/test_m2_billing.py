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


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)


# ---------------------------------------------------------------- billed cost


def test_anthropic_cost_is_usage_times_catalog_price():
    c = anthropic_cost(HAIKU, {"input_tokens": 1000, "output_tokens": 500})
    assert close(c.usd, (1000 * 0.10 + 500 * 0.50) / 1e6)
    assert c.usage.input_tokens == 1000 and c.usage_source == "anthropic.usage"
    assert c.flags == ()


def test_anthropic_cost_with_cache_reads_and_both_cache_lifetimes():
    usage = {"input_tokens": 100, "output_tokens": 200, "cache_read_input_tokens": 2000,
             "cache_creation_input_tokens": 400,
             "cache_creation": {"ephemeral_5m_input_tokens": 100,
                                "ephemeral_1h_input_tokens": 300}}  # fmt: skip
    c = anthropic_cost(SONNET, usage)
    want = (100 * 2.0 + 200 * 10.0 + 2000 * 0.10 + 100 * 2.50 + 300 * 4.00) / 1e6
    assert close(c.usd, want)
    assert c.usage.cache_creation_5m_input_tokens == 100
    assert c.usage.cache_creation_1h_input_tokens == 300


def test_haiku_long_context_tier_counts_cache_tokens():
    # 90k uncached + 20k cache reads = 110k > 100k: every token pays the higher tier.
    usage = {"input_tokens": 90_000, "output_tokens": 1000, "cache_read_input_tokens": 20_000}
    c = anthropic_cost(HAIKU, usage)
    assert close(c.usd, (90_000 * 0.50 + 1000 * 2.50 + 20_000 * 0.05) / 1e6)
    assert any("over 100000" in b for b in c.basis)


def test_cache_writes_without_ttl_breakdown_priced_at_1h_and_flagged():
    usage = {"input_tokens": 10, "output_tokens": 10, "cache_creation_input_tokens": 1000}
    c = anthropic_cost(OPUS, usage)
    assert close(c.usd, (10 * 4.0 + 10 * 20.0 + 1000 * 8.0) / 1e6)
    assert "cache_ttl_unknown_priced_1h" in c.flags


def test_raw_usage_is_kept_numbers_only():
    usage = {"input_tokens": 5, "output_tokens": 7, "service_tier": "standard",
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
    g.settle(r, anthropic_cost(HAIKU, {"input_tokens": 1000, "output_tokens": 0}))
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
        self.usage = usage or ({"input_tokens": 100, "output_tokens": 100}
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
    c = anthropic_cost(HAIKU, {"input_tokens": 1, "output_tokens": 1, "echo": prompt})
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
