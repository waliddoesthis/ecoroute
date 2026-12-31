"""Milestone 2 statistics: paired bootstrap, ratio of sums, verdict end to end, MDE. No network."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ecoroute.m2.schema import (
    PREREGISTERED,
    endpoint_verdict,
    load_config,
    overall_verdict,
    verdict,
)
from ecoroute.m2.stats import (
    PendingError,
    Settings,
    SystemData,
    analyse,
    analyse_endpoint,
    bootstrap_indices,
    code_sd,
    compare,
    format_mde_table,
    mde,
    mde_from_measured_sd,
    mde_table,
    paired_sd,
    quality_array,
    ratio_of_sums,
    settings_from_config,
    table_rows,
)

HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"
E = "fixed_router"
FAST = Settings(resamples=2000)


def test_settings_are_the_preregistered_values():
    s = Settings()
    assert (s.resamples, s.seed, s.level) == (10000, 20261230, 0.90)
    assert s.always_row == HAIKU and s.fixed_order == (HAIKU, SONNET, OPUS)
    assert settings_from_config(load_config()) == s


# ---------------------------------------------------------------- bootstrap


def test_same_seed_same_ci_and_other_seed_differs():
    rng = np.random.default_rng(7)
    qe, qf = rng.uniform(size=50), rng.uniform(size=50)
    ce, cf = rng.uniform(1, 2, 50), rng.uniform(1, 2, 50)
    a = compare(qe, ce, qf, cf, bootstrap_indices(50, 10000, 20261230), 0.90)
    b = compare(qe, ce, qf, cf, bootstrap_indices(50, 10000, 20261230), 0.90)
    c = compare(qe, ce, qf, cf, bootstrap_indices(50, 10000, 1), 0.90)
    assert a == b
    assert a.d_ci != c.d_ci


def test_full_analysis_is_deterministic():
    sy = _systems(np.random.default_rng(3), 40, d_haiku=0.0, cost_e=0.5)
    r1, r2 = analyse_endpoint("chat", sy), analyse_endpoint("chat", sy)
    assert table_rows(r1) == table_rows(r2)
    assert (r1.resamples, r1.seed) == (10000, 20261230)


def test_ratio_of_sums_not_mean_of_ratios():
    ce = np.array([1.0, 3.0])
    cf = np.array([1.0, 4.0])
    assert ratio_of_sums(ce, cf) == pytest.approx(4.0 / 5.0)  # mean of ratios = (1 + 0.75) / 2
    idx = np.array([[0, 0], [1, 1], [0, 1]])
    np.testing.assert_allclose(ratio_of_sums(ce, cf, idx), [1.0, 0.75, 0.8])
    with pytest.raises(ValueError):
        ratio_of_sums(ce, np.zeros(2))


def test_d_and_r_use_the_same_resample_indices():
    qe, qf = np.array([1.0, 0.0, 0.5]), np.array([0.0, 0.0, 0.5])
    ce, cf = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])
    idx = np.array([[0, 0, 0]] * 10 + [[1, 2, 2]] * 10)
    c = compare(qe, ce, qf, cf, idx, 0.90)
    # Resample [0,0,0]: D = 1, R = 0.5. Resample [1,2,2]: D = 0, R = 8/6.
    assert c.d_ci == pytest.approx((0.0, 1.0))
    assert c.r_ci == pytest.approx((0.5, 8 / 6))
    assert c.d == pytest.approx(1 / 3) and c.r == pytest.approx(6 / 6)


def test_one_index_set_shared_by_all_comparisons(monkeypatch):
    import ecoroute.m2.stats as st

    calls = []
    real = st.bootstrap_indices
    monkeypatch.setattr(st, "bootstrap_indices", lambda *a: calls.append(a) or real(*a))
    analyse_endpoint("chat", _systems(np.random.default_rng(0), 20, 0.0, 0.5, extra=True), FAST)
    assert len(calls) == 1


def test_ci_coverage_about_90_percent():
    # Known effect: q_E ~ Beta(2.2, 1.8) (mean 0.55), q_F ~ Beta(2, 2) (mean 0.5), so D = 0.05;
    # c_E = 0.3 x U(0.5, 1.5), c_F = U(0.5, 1.5), so R = 0.3. Few resamples to stay cheap.
    rng = np.random.default_rng(20261230)
    sims, n, hit_d, hit_r = 200, 100, 0, 0
    for k in range(sims):
        qf, qe = rng.beta(2, 2, n), rng.beta(2.2, 1.8, n)
        cf, ce = rng.uniform(0.5, 1.5, n), 0.3 * rng.uniform(0.5, 1.5, n)
        c = compare(qe, ce, qf, cf, bootstrap_indices(n, 1000, k), 0.90)
        hit_d += c.d_ci[0] <= 0.05 <= c.d_ci[1]
        hit_r += c.r_ci[0] <= 0.3 <= c.r_ci[1]
    assert 0.85 <= hit_d / sims <= 0.95
    assert 0.85 <= hit_r / sims <= 0.95


# ---------------------------------------------------------------- inputs


def test_ungraded_is_pending_never_zero():
    # D10(b), D15(c): an ungraded item is pending; it is never scored as ungraded_score (0).
    with pytest.raises(PendingError, match="pending"):
        quality_array([1.0, None, 0.5])
    with pytest.raises(PendingError):
        quality_array([None], ungraded_score=0.0)
    q, k = quality_array([1.0, 0.0, 0.5])
    assert q.tolist() == [1.0, 0.0, 0.5] and k == 0
    sy = {m: SystemData([0.5] * 4, [1.0] * 4) for m in (HAIKU, SONNET, OPUS)}
    sy[E] = SystemData([1.0, None, 0.5, 0.0], [0.5] * 4, retries=3, timeouts_unconfirmed=1)
    with pytest.raises(PendingError):
        analyse_endpoint("chat", sy, FAST)  # no verdict while a grade is pending
    sy[E] = SystemData([1.0, 0.0, 0.5, 0.0], [0.5] * 4, retries=3, timeouts_unconfirmed=1)
    row = analyse_endpoint("chat", sy, FAST).row(E)
    assert row.mean_q == pytest.approx(0.375) and row.ungraded == 0
    assert (row.retries, row.timeouts_unconfirmed) == (3, 1)
    assert row.vs[HAIKU].d == pytest.approx(0.375 - 0.5)
    with pytest.raises(PendingError):
        paired_sd([1.0, None], [0.0, 0.0])


@pytest.mark.parametrize("bad", [[1.2], [-0.1], [float("nan")], ["0.5"], [True]])
def test_bad_scores_raise(bad):
    with pytest.raises((ValueError, TypeError)):
        quality_array(bad)


def test_bad_systems_raise():
    good = {m: SystemData([0.5] * 3, [1.0] * 3) for m in (HAIKU, SONNET, OPUS, E)}
    with pytest.raises(ValueError, match="missing"):
        analyse_endpoint("chat", {k: v for k, v in good.items() if k != HAIKU}, FAST)
    with pytest.raises(ValueError, match="missing"):
        analyse_endpoint("chat", {k: v for k, v in good.items() if k != E}, FAST)
    with pytest.raises(ValueError, match="items"):
        analyse_endpoint("chat", {**good, E: SystemData([0.5] * 2, [1.0] * 2)}, FAST)
    with pytest.raises(ValueError, match="costs"):
        analyse_endpoint("chat", {**good, E: SystemData([0.5] * 3, [1.0] * 2)}, FAST)
    with pytest.raises(ValueError, match="cost"):
        analyse_endpoint("chat", {**good, E: SystemData([0.5] * 3, [1.0, -1.0, 1.0])}, FAST)


@pytest.mark.parametrize(
    "chat,code",
    [
        ("pass", "FAIL"),
        ("PASS", "fail"),
        ("PASSED", "PASS"),
        ("", "PASS"),
        (None, "PASS"),
        ("PASS", 1),
    ],
)
def test_overall_verdict_rejects_unknown_outcomes(chat, code):
    with pytest.raises(ValueError):
        overall_verdict(chat, code)


def test_endpoint_verdict_rejects_bad_inputs():
    d = {m: (-0.03, 0.07) for m in (HAIKU, SONNET, OPUS)}
    r = {m: (0.5, 0.6) for m in (HAIKU, SONNET, OPUS)}
    assert endpoint_verdict(d, r) == (HAIKU, "PASS")
    with pytest.raises(ValueError):
        endpoint_verdict({HAIKU: d[HAIKU], SONNET: d[SONNET]}, r)  # missing Opus
    with pytest.raises(ValueError):
        endpoint_verdict(d, {**r, "gpt-x": (0.5, 0.6)})  # unknown model
    with pytest.raises(ValueError):
        endpoint_verdict(d, r, fallback="claude-unknown")
    with pytest.raises(ValueError):
        endpoint_verdict(d, r, fixed_order=())
    with pytest.raises(ValueError):
        endpoint_verdict(d, [(0.5, 0.6)] * 3)


# ---------------------------------------------------------------- tables


def test_always_haiku_row_in_every_table():
    sy = _systems(np.random.default_rng(1), 30, d_haiku=0.3, cost_e=0.2, extra=True)
    res = analyse(sy, sy, FAST)
    for ep in (res.chat, res.code):
        rows = table_rows(ep)
        names = [r["system"] for r in rows]
        assert names[:3] == [HAIKU, SONNET, OPUS]
        assert {E, "unchanged_router", "openrouter_auto"} <= set(names)
        haiku = rows[0]
        assert haiku["D_claude-haiku-5-5"] == 0.0 and haiku["R_claude-haiku-5-5"] == 1.0
        for r in rows:
            for f in (HAIKU, SONNET, OPUS):
                assert {f"D_{f}", f"D_{f}_ci", f"R_{f}", f"R_{f}_ci"} <= set(r)
    with pytest.raises(ValueError, match="missing"):
        analyse_endpoint("chat", {k: v for k, v in sy.items() if k != HAIKU}, FAST)


# ---------------------------------------------------------------- verdict end to end


def _systems(rng, n, d_haiku, cost_e, d_e=0.0, noise=0.05, extra=False):
    """Fixed models and E. Sonnet and Opus have q ~ base; Haiku base - d_haiku; E base + d_e
    (plus noise). Costs per item: Haiku 1, Sonnet 10, Opus 20, E cost_e x Sonnet's."""
    base = rng.uniform(0.3, 0.9, n)

    def q(shift):
        return np.clip(base + shift + rng.normal(0, noise, n), 0, 1).tolist()

    sy = {
        HAIKU: SystemData(q(-d_haiku), [1.0] * n),
        SONNET: SystemData(q(0.0), [10.0] * n),
        OPUS: SystemData(q(0.0), [20.0] * n),
        E: SystemData(q(d_e), (cost_e * 10.0 * rng.uniform(0.8, 1.2, n)).tolist()),
    }
    if extra:
        sy["unchanged_router"] = SystemData(q(0.0), [12.0] * n)
        sy["openrouter_auto"] = SystemData(q(0.0), [15.0] * n, retries=2)
    return sy


def test_end_to_end_pass():
    rng = np.random.default_rng(11)
    # Haiku much worse (skipped as F*), E as good as Sonnet at 30% of its cost.
    chat = _systems(rng, 200, d_haiku=0.3, cost_e=0.3)
    code = _systems(rng, 30, d_haiku=0.3, cost_e=0.3, noise=0.1)
    res = analyse(chat, code)
    assert (res.chat.f_star, res.chat.outcome) == (SONNET, "PASS")
    assert res.code.outcome != "FAIL"
    assert res.overall == "PASS"


def test_end_to_end_fail_on_quality():
    rng = np.random.default_rng(12)
    # E worse than every fixed model by 0.2: F* = Haiku (cheapest not shown worse), upper(D) < -delta.
    chat = _systems(rng, 200, d_haiku=0.0, cost_e=0.05, d_e=-0.2)
    code = _systems(rng, 30, d_haiku=0.0, cost_e=0.05, noise=0.3)
    res = analyse(chat, code)
    assert (res.chat.f_star, res.chat.outcome) == (HAIKU, "FAIL")
    assert res.chat.row(E).vs[HAIKU].d_ci[1] < -0.05
    assert res.overall == "FAIL"


def test_end_to_end_fail_on_cost_and_code_blocks():
    rng = np.random.default_rng(13)
    # Chat: E equal to Haiku but more expensive (R ~ 3): FAIL on cost.
    chat = _systems(rng, 200, d_haiku=0.0, cost_e=0.3)
    res = analyse(chat, _systems(rng, 30, d_haiku=0.3, cost_e=0.3))
    assert (res.chat.f_star, res.chat.outcome) == (HAIKU, "FAIL")
    assert res.chat.row(E).vs[HAIKU].r_ci[0] > 0.75
    # Chat PASS but code FAIL: overall FAIL.
    chat = _systems(rng, 200, d_haiku=0.3, cost_e=0.3)
    code = _systems(rng, 60, d_haiku=0.0, cost_e=0.3, d_e=-0.4)
    res = analyse(chat, code)
    assert (res.chat.outcome, res.code.outcome, res.overall) == ("PASS", "FAIL", "FAIL")


def test_end_to_end_inconclusive():
    rng = np.random.default_rng(14)
    # E slightly worse than Sonnet (-0.05) with noisy items and few of them: the D interval spans
    # -delta, the cost passes. Code is inconclusive too.
    chat = _systems(rng, 40, d_haiku=0.4, cost_e=0.3, d_e=-0.05, noise=0.25)
    code = _systems(rng, 30, d_haiku=0.4, cost_e=0.3, d_e=-0.05, noise=0.25)
    res = analyse(chat, code)
    assert res.chat.f_star == SONNET
    lo, hi = res.chat.row(E).vs[SONNET].d_ci
    assert lo < -0.05 <= hi
    assert res.chat.outcome == "INCONCLUSIVE"
    assert res.overall == "INCONCLUSIVE"


def test_end_to_end_d12_cost_fail_against_an_unsettled_f_star_is_inconclusive():
    rng = np.random.default_rng(16)
    # E a little better than Haiku, noisy, 30 items: D_Haiku's interval spans +delta (about
    # [-0.08, +0.09]), so Haiku is neither shown worse than E by more than delta nor shown not to
    # be. E costs about 3x Haiku: a cost FAIL against Haiku, INCONCLUSIVE under D12 (FAIL before).
    chat = _systems(rng, 30, d_haiku=0.0, cost_e=0.3, d_e=0.10, noise=0.2)
    res = analyse_endpoint("chat", chat, FAST)
    vs = res.row(E).vs[HAIKU]
    assert res.f_star == HAIKU
    assert vs.r_ci[0] > 0.75 and vs.d_ci[0] <= 0.05 < vs.d_ci[1]
    assert res.outcome == "INCONCLUSIVE"
    assert verdict(vs.d_ci, vs.r_ci, inconclusive_if_not_shown_equal=False) == "FAIL"
    code = _systems(rng, 30, d_haiku=0.4, cost_e=0.3, d_e=-0.05, noise=0.25)
    assert analyse(chat, code, FAST).overall != "PASS"
    # The same cost FAIL against a settled Haiku (200 quiet items, D near 0) stays FAIL.
    settled = analyse_endpoint("chat", _systems(rng, 200, d_haiku=0.0, cost_e=0.3), FAST)
    assert settled.f_star == HAIKU and settled.row(E).vs[HAIKU].d_ci[1] <= 0.05
    assert settled.outcome == "FAIL"


def test_f_star_fallback_when_every_fixed_model_is_shown_worse():
    rng = np.random.default_rng(15)
    base = rng.uniform(0.2, 0.4, 100)
    sy = {
        HAIKU: SystemData(base.tolist(), [1.0] * 100),
        SONNET: SystemData(base.tolist(), [10.0] * 100),
        OPUS: SystemData(base.tolist(), [20.0] * 100),
        E: SystemData(np.clip(base + 0.3, 0, 1).tolist(), [5.0] * 100),
    }
    res = analyse_endpoint("chat", sy, FAST)
    assert res.f_star == OPUS and res.outcome == "PASS"
    # The fallback F* has lower(D) > +delta, so D12 never applies: a cost FAIL stays FAIL.
    sy[E] = SystemData(sy[E].q, [30.0] * 100)
    res = analyse_endpoint("chat", sy, FAST)
    assert res.f_star == OPUS and res.row(E).vs[OPUS].d_ci[0] > 0.05
    assert res.outcome == "FAIL"


# ---------------------------------------------------------------- MDE

PROTOCOL_MDE = {  # docs/m2-protocol.md, MDE table
    "100+30": ([0.124, 0.075, 0.062], [0.321, 0.249, 0.203]),
    "200+60": ([0.088, 0.053, 0.044], [0.227, 0.176, 0.144]),
    "400+100": ([0.062, 0.037, 0.031], [0.176, 0.136, 0.111]),
}


def test_mde_matches_the_protocol_table():
    rows = mde_table()
    assert [r["size"] for r in rows] == list(PROTOCOL_MDE)
    for r in rows:
        chat, code = PROTOCOL_MDE[r["size"]]
        assert [round(v, 3) for v in r["chat"].values()] == chat
        assert [round(v, 3) for v in r["code"].values()] == code
    text = format_mde_table()
    assert "100+30   | 0.124 / 0.075 / 0.062 | 0.321 / 0.249 / 0.203" in text


def test_mde_formula_and_assumptions():
    assert mde(0.5, 100) == pytest.approx(2.487 * 0.05)
    assert code_sd(0.25) == pytest.approx(0.5)
    assert PREREGISTERED["mde.factor"] == 2.487
    with pytest.raises(ValueError):
        mde(0.5, 0)
    with pytest.raises(ValueError):
        code_sd(1.5)


def test_mde_from_measured_sd_after_the_pilot():
    rng = np.random.default_rng(5)
    a, b = rng.uniform(size=10).tolist(), rng.uniform(size=10).tolist()
    sd = paired_sd(a, b)
    assert sd == pytest.approx(float(np.std(np.subtract(a, b), ddof=1)))
    assert paired_sd([1.0, 0.0], [0.0, 0.0]) == pytest.approx(np.std([1.0, 0.0], ddof=1))
    rows = mde_from_measured_sd(0.3, 0.5)
    assert [r["size"] for r in rows] == ["100+30", "200+60", "400+100"]
    assert rows[0]["chat"] == pytest.approx(0.075, abs=5e-4)
    assert rows[2]["code"] == pytest.approx(2.487 * 0.5 / 10)
    # A different size grid comes from the settings.
    s = replace(Settings(), sizes={"50": {"chat": 50, "code": 10}})
    assert mde_from_measured_sd(0.5, 0.5, s)[0]["chat"] == pytest.approx(2.487 * 0.5 / 50**0.5)
