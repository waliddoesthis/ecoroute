"""Milestone 2 report, round-2 task 24: D12 (cost FAIL -> INCONCLUSIVE), D14 (two cost scenarios),
pending never 0 (D10(c), D15(c)), D16 (a content-policy drop leaves every system), hard-stop codes,
known limits and data. Synthetic records only; no network, no key, no paid call."""

from __future__ import annotations

import dataclasses
import socket

import pytest

from ecoroute.m2 import replay as rp
from ecoroute.m2 import report as rpt
from ecoroute.m2.schema import endpoint_verdict, load_config, scenario_verdict, verdict
from tests.test_m2_dryrun import (
    AUTO,
    HAIKU,
    JUDGE,
    OPUS,
    SONNET,
    _call,
    build,
    world,
)

DELTA = 0.05


@pytest.fixture(scope="module")
def cfg():
    return load_config(rpt.Path(__file__).resolve().parent.parent / "configs" / "m2.yaml")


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


def _row(e, system, rows=None):
    return next(r for r in (rows or e["rows"]) if r["system"] == system)


# ---------------------------------------------------------------- D12


def test_d12_pass_and_quality_fail_unchanged():
    assert verdict((-0.05, 0.02), (0.40, 0.75)) == "PASS"  # both bounds exactly at the limits
    assert verdict((-0.12, -0.051), (0.40, 0.60)) == "FAIL"  # quality FAIL: upper(D) < -delta
    assert verdict((-0.12, -0.051), (0.80, 0.90)) == "FAIL"  # quality FAIL, also cost: still FAIL


@pytest.mark.parametrize(
    ("d_ci", "expected"),
    [
        ((0.00, 0.05), "FAIL"),  # upper(D) == +delta: F* is shown not worse by more than delta
        ((0.00, 0.05 + 1e-9), "INCONCLUSIVE"),  # just above +delta: not shown either way
        ((0.05, 0.20), "INCONCLUSIVE"),  # lower(D) == +delta: still F* and not shown equal
        ((-0.02, 0.049999), "FAIL"),
    ],
)
def test_d12_cost_fail_boundary_at_exactly_delta(d_ci, expected):
    assert verdict(d_ci, (0.80, 0.95)) == expected
    # Never a PASS, and without D12 every one of these is a FAIL.
    assert verdict(d_ci, (0.80, 0.95), inconclusive_if_not_shown_equal=False) == "FAIL"


def test_d12_f_star_selection_at_exactly_delta_and_opus_fallback_unchanged():
    cost_fail = {m: (0.80, 0.95) for m in (HAIKU, SONNET, OPUS)}
    # lower(D_Haiku) == +delta: Haiku is still F* (not shown worse), and not shown equal.
    d = {HAIKU: (0.05, 0.20), SONNET: (0.0, 0.04), OPUS: (-0.01, 0.03)}
    assert endpoint_verdict(d, cost_fail) == (HAIKU, "INCONCLUSIVE")
    # lower(D_Haiku) just above +delta: Haiku is shown worse, F* moves to Sonnet (shown equal).
    d = {HAIKU: (0.05 + 1e-9, 0.20), SONNET: (0.0, 0.04), OPUS: (-0.01, 0.03)}
    assert endpoint_verdict(d, cost_fail) == (SONNET, "FAIL")
    # Every fixed model shown worse: the fallback F* is Opus, and its cost FAIL stays a FAIL.
    d = {m: (0.06, 0.30) for m in (HAIKU, SONNET, OPUS)}
    assert endpoint_verdict(d, cost_fail) == (OPUS, "FAIL")
    assert endpoint_verdict(d, {m: (0.4, 0.6) for m in d}) == (OPUS, "PASS")


def test_d12_ambiguous_f_star_cost_fail_is_inconclusive_in_the_report(cfg):
    # E always picks Opus; Haiku is good on 38 of 40 chat items, so D vs Haiku is about +0.044
    # with a CI across +0.05; E costs 20x Haiku: a cost FAIL against an F* not shown equal.
    rep = build(cfg, world(0.95, "opus", code=(0.5, "smart")))
    chat = rep["endpoints"]["chat"]
    assert chat["f_star"] == HAIKU
    c = _row(chat, "fixed_router")["vs"][HAIKU]
    lo, hi = c["d_ci"]
    assert lo <= DELTA < hi and c["r_ci"][0] > 0.75
    assert chat["outcome"] == "INCONCLUSIVE"
    d = {f: tuple(v["d_ci"]) for f, v in _row(chat, "fixed_router")["vs"].items()}
    r = {f: tuple(v["r_ci"]) for f, v in _row(chat, "fixed_router")["vs"].items()}
    assert endpoint_verdict(d, r, inconclusive_if_not_shown_equal=False) == (HAIKU, "FAIL")
    assert rep["overall"] == "INCONCLUSIVE"
    assert "measured saving" not in rep["statement"]


# ---------------------------------------------------------------- D14


def _timeout(item, model, attempt=5, worst=0.05):
    c = _call(item, "chat" if item.startswith("chat") else "code", model, attempt, cost=None,
              status="timeout_unconfirmed", kind="timeout")  # fmt: skip
    return dataclasses.replace(c, worst_case_usd=worst)


def test_d14_no_unconfirmed_attempt_one_scenario(cfg):
    rep = build(cfg, world(0.5, "smart"))
    for e in rep["endpoints"].values():
        assert e["scenarios_differ"] is False and e["worst_case_estimate"] is None
        assert e["outcome_by_scenario"] == {"zero": e["outcome"], "worst_case": e["outcome"]}
    assert rep["overall_by_scenario"] == {"zero": "PASS", "worst_case": "PASS"}
    assert "worst case (estimate)" not in rpt.render_markdown(rep)


def test_d14_scenarios_agree_verdict_kept_and_smaller_saving_quoted(cfg):
    calls, scores, rows = world(0.5, "smart")
    # A small unconfirmed attempt on an easy chat item, where E picks Haiku: E's cost rises a
    # little in the worst case; both scenarios still PASS.
    calls.append(_timeout("chat-000", HAIKU, worst=0.005))
    rep = build(cfg, (calls, scores, rows))
    chat = rep["endpoints"]["chat"]
    assert chat["scenarios_differ"] is True
    assert chat["outcome_by_scenario"] == {"zero": "PASS", "worst_case": "PASS"}
    assert chat["outcome"] == "PASS" and rep["overall"] == "PASS"
    rz = _row(chat, "fixed_router")["vs"][SONNET]["r"]
    rw = _row(chat, "fixed_router", chat["worst_case_estimate"]["rows"])["vs"][SONNET]["r"]
    assert rz == pytest.approx(0.22 / 0.40) and rw == pytest.approx(0.225 / 0.40)
    st = rep["statement"]
    assert f"R = {rw:.3f}" in st and f"R = {rz:.3f}" not in st  # the smaller saving
    assert "worst case: an estimate" in st
    md = rpt.render_markdown(rep)
    assert "| chat (primary), unconfirmed at worst case (estimate) | Always Sonnet 5.6 |" in md


def test_d14_scenarios_disagree_inconclusive_and_no_savings_statement(cfg):
    calls, scores, rows = world(0.5, "smart")
    for i in range(4):  # E picks Haiku on these easy items: +$0.20 in the worst case
        calls.append(_timeout(f"chat-{i:03d}", HAIKU, worst=0.05))
    rep = build(cfg, (calls, scores, rows))
    chat = rep["endpoints"]["chat"]
    by = chat["outcome_by_scenario"]
    assert by["zero"] == "PASS" and by["worst_case"] != "PASS"
    assert chat["outcome"] == scenario_verdict(by) == "INCONCLUSIVE"
    assert rep["overall_by_scenario"]["zero"] == "PASS"
    assert rep["overall"] == "INCONCLUSIVE"
    assert "two cost scenarios disagree" in chat["outcome_note"]
    st, md = rep["statement"], rpt.render_markdown(rep)
    assert st.startswith("Overall INCONCLUSIVE") and "measured saving" not in st
    assert "measured saving" not in md and "they differ, so INCONCLUSIVE (D14)" in md
    assert "Worst-case scenario (estimate" in md


def test_200_with_error_cost_from_the_guard_or_unconfirmed(cfg):
    calls, scores, rows = world(0.5, "smart")
    # An Auto 200-with-error (code 502) with no usage in its body: the record has no cost_usd.
    err = _call("chat-010", "chat", AUTO, 2, cost=None, status="timeout_unconfirmed")
    err = dataclasses.replace(err, status="error", http_status=502, error_kind="http_502")
    calls.append(err)
    base = _row(build(cfg, world(0.5, "smart"))["endpoints"]["chat"], AUTO)["billed_total_usd"]
    # Without guard information: unconfirmed, $0 and its worst case.
    rep = build(cfg, (calls, scores, rows))
    chat = rep["endpoints"]["chat"]
    assert _row(chat, AUTO)["billed_total_usd"] == pytest.approx(base)
    w = _row(chat, AUTO, chat["worst_case_estimate"]["rows"])["billed_total_usd"]
    assert w == pytest.approx(base + 0.05)
    assert rep["counts"]["unconfirmed"]["answer"]["attempts"] == 1
    # With the guard's state: settled from the /api/v1/generation lookup, it shows as billed.
    state = {"entries": {err.call_id: {"status": "settled", "billed": "0.003"}}}
    rep = rpt.build_report(cfg, calls, scores, rows, split="test", run_id="x",
                           protocol_path=rpt.Path(__file__).resolve().parent.parent / "docs"
                           / "m2-protocol.md", guard_state=state)  # fmt: skip
    chat = rep["endpoints"]["chat"]
    assert chat["scenarios_differ"] is False
    assert _row(chat, AUTO)["billed_total_usd"] == pytest.approx(base + 0.003)
    assert rep["counts"]["unconfirmed"]["answer"]["attempts"] == 0
    # An OpenRouter HTTP error the guard settled to $0 (summary flag error_not_charged).
    summary = {"spent_usd": 1.0, "held_usd": 0.0, "max_usd": 5.0,
               "flags": [{"call_id": err.call_id, "flag": "error_not_charged"}]}  # fmt: skip
    rep = rpt.build_report(cfg, calls, scores, rows, split="test", run_id="x",
                           protocol_path=rpt.Path(__file__).resolve().parent.parent / "docs"
                           / "m2-protocol.md", guard_summary=summary)  # fmt: skip
    assert rep["endpoints"]["chat"]["scenarios_differ"] is False
    assert _row(rep["endpoints"]["chat"], AUTO)["billed_total_usd"] == pytest.approx(base)


def test_guard_costs_and_attempt_cost():
    known = rp.guard_costs({"flags": [{"call_id": "a", "flag": "error_not_charged"}],
                            "entries": {"b": {"status": "settled", "billed": "0.25"},
                                        "c": {"status": "held", "billed": None}}})  # fmt: skip
    assert known == {"a": 0.0, "b": 0.25, "c": None}
    held = dataclasses.replace(_call("chat-000", "chat", HAIKU, 1, cost=None,
                                     status="timeout_unconfirmed"), call_id="c")  # fmt: skip
    assert rp.attempt_cost(held, known) == (0.0, 0.05)
    assert rp.scenario_cost(held, "zero", known) == (0.0, True)
    assert rp.scenario_cost(held, "worst_case", known) == (0.05, True)
    reconciled = dataclasses.replace(held, call_id="b")
    assert rp.attempt_cost(reconciled, known) == (0.25, None)
    connect = dataclasses.replace(held, status="error", error_kind="connect_error")
    assert rp.attempt_cost(connect, {}) == (0.0, None)  # nothing sent, nothing billed


# ---------------------------------------------------------------- pending, never 0


def test_answer_without_an_ok_record_is_pending_and_refused(cfg):
    calls, scores, rows = world(0.5, "smart")
    # Opus on chat-007 ended its round with 503s only: no ok record, no score.
    calls = [c for c in calls if not (c.item_id == "chat-007" and c.model == OPUS)]
    scores = [s for s in scores if not (s.item_id == "chat-007" and s.model == OPUS)]
    for a in (1, 2, 3):
        calls.append(_call("chat-007", "chat", OPUS, a, cost=0.0, status="error", http=503,
                           kind="http_503"))  # fmt: skip
    with pytest.raises(rpt.ReportError, match="pending"):
        build(cfg, (calls, scores, rows))


def test_chat_answer_without_a_judge_score_is_pending_and_refused(cfg):
    calls, scores, rows = world(0.5, "smart")
    scores = [s for s in scores if not (s.item_id == "chat-011" and s.model == SONNET)]
    with pytest.raises(rpt.ReportError, match="pending"):
        build(cfg, (calls, scores, rows))


# ---------------------------------------------------------------- D16


def _policy(item, model, attempt, role_model=None):
    ep = "chat" if item.startswith("chat") else "code"
    c = _call(item, ep, role_model or model, attempt, cost=0.0, status="error", http=403,
              kind="policy_refusal")  # fmt: skip
    return dataclasses.replace(c, usage=None, usage_source=None, cost_usd=None,
                               provider_cost_usd=None)  # fmt: skip


def test_d16_policy_refusal_drops_the_item_for_every_system(cfg):
    calls, scores, rows = world(0.5, "smart")
    # Every system's score on chat-003 is already written; then an Auto answer attempt and, on
    # chat-021, a judge call are rejected with a content-policy error.
    calls.append(_policy("chat-003", AUTO, 2))
    calls.append(_policy("chat-021", JUDGE, 2))
    rep = build(cfg, (calls, scores, rows))
    chat = rep["endpoints"]["chat"]
    assert chat["n"] == 38 and rep["endpoints"]["code"]["n"] == 20
    for r in chat["rows"]:
        assert r["n"] == 38
    ids = {r["item_id"] for r in rep["items"]["chat"]}
    assert "chat-003" not in ids and "chat-021" not in ids and len(ids) == 38
    assert [d["item_id"] for d in rep["dropped"]] == ["chat-003", "chat-021"]
    assert rep["dropped"][0]["system"] == AUTO and rep["dropped"][0]["role"] == "answer"
    assert rep["dropped"][1]["role"] == "judge" and rep["dropped"][1]["http_status"] == 403
    k = rep["counts"]
    assert k["dropped_items"] == 2 and k["policy_refusals"] == 2
    # The dropped items' billed answers are on a line of their own, in no system's cost.
    son = _row(chat, SONNET)
    assert son["billed_total_usd"] == pytest.approx(38 * 0.01)
    assert k["dropped_billed_usd"] == pytest.approx(2 * (0.001 + 0.01 + 0.02 + 0.01 + 3 * 0.02))
    md = rpt.render_markdown(rep)
    assert "## Items dropped for every system (D16)" in md and "| chat-003 | chat |" in md
    assert "MDE at this run's size (n = 38" in md


# ---------------------------------------------------------------- hard stops, limits, data


def test_every_hard_stop_code_is_listed(cfg):
    calls, scores, rows = world(0.5, "smart")
    codes = [(400, "hard_http_400"), (401, "hard_http_401"), (403, "hard_http_403"),
             (404, "hard_http_404"), (422, "hard_http_422"), (200, "hard_error_in_200_bad_code"),
             (None, "judge_reasoning_over_bound"),
             (None, "auto_served_outside_allowed_models")]  # fmt: skip
    for n, (http, kind) in enumerate(codes):
        model = JUDGE if kind == "judge_reasoning_over_bound" else AUTO if "auto" in kind else HAIKU
        calls.append(_call(f"chat-0{10 + n}", "chat", model, 7, cost=0.0, status="error",
                           http=http, kind=kind))  # fmt: skip
    rep = build(cfg, (calls, scores, rows))
    k = rep["counts"]
    assert k["hard_stopped"] == len(codes)
    assert k["hard_stop_codes"] == {kind: 1 for _, kind in codes}
    assert k["hard_stops_4xx"] == 5
    md = rpt.render_markdown(rep)
    for _, kind in codes:
        assert f"{kind} 1" in md
    for needle in ("400, 401, 403 and 404", "non-retryable 4xx", "OpenRouter 200 body",
                   "hard_error_in_200_bad_code"):  # fmt: skip
        assert needle in rep["hard_stop_rule"] and needle in md


def test_refusals_and_empty_stops_at_the_limit_are_counted(cfg):
    calls, scores, rows = world(0.5, "smart")
    i = next(n for n, c in enumerate(calls) if c.item_id == "chat-004" and c.model == OPUS)
    calls[i] = dataclasses.replace(calls[i], error_kind="refusal_cyber")
    j = next(n for n, c in enumerate(calls) if c.item_id == "chat-005" and c.model == OPUS)
    calls[j] = dataclasses.replace(calls[j], error_kind="stop_at_limit",
                                   answer_sha256=rpt.EMPTY_SHA256)  # fmt: skip
    k = build(cfg, (calls, scores, rows))["counts"]
    assert k["refusals"] == 1 and k["stopped_at_limit"] == 1
    assert k["stopped_at_limit_without_text"] == 1


def test_known_limits_and_data_sections(cfg):
    rep = build(cfg, world(0.5, "smart"))
    lim = " ".join(rep["known_limits"])
    assert "blocks the report" not in lim
    for needle in ("picks its own reasoning effort", "summarized thinking", "contamination",
                   "uniform", "do", "refusal billing categories", "1.3", "35 percent",
                   "content_filter", "pending under D15(a)", "which call comes first",
                   "guardrail 403", "persistent 429", "/api/v1/generation"):  # fmt: skip
        assert needle in lim, needle
    code = rep["data"]["code"]
    assert code["revision"] == "b2d74c91837c3f2a20c1299ae98133cbe7cfa077"
    assert code["licence"] == "Apache-2.0" and "evalplus/mbppplus" in code["attribution"]
    md = rpt.render_markdown(rep)
    assert "## Known limits" in md and "revision b2d74c91837c3f2a20c1299ae98133cbe7cfa077" in md


def test_protocol_d8e_correction_note_and_sandbox_docstring():
    root = rpt.Path(__file__).resolve().parent.parent
    text = " ".join((root / "docs" / "m2-protocol.md").read_text(encoding="utf-8").split())
    d8 = text[text.index("**D8, 2026-12-30"):text.index("**D9, 2026-12-30")]
    assert "_Correction note added 2026-12-31" in d8
    assert "Google's model page for the judge model, read 2026-12-31" in d8
    assert "accepted but ignored" in d8 and "temperature 0 has no effect" in d8
    assert "not a protocol change" in d8
    doc = (root / "scripts" / "m2_sandbox_check.py").read_text(encoding="utf-8")
    assert "with only the memory raised" not in doc
    assert "per-case timeout also raised to 60 s" in " ".join(doc.split())


# ---------------------------------------------------------------- round 2, task 24b


def test_worst_case_saving_is_labelled_an_estimate_with_its_baseline_never_measured(cfg):
    calls, scores, rows = world(0.5, "smart")
    calls.append(_timeout("chat-000", HAIKU, worst=0.005))  # the worst-case R is the larger one
    rep = build(cfg, (calls, scores, rows))
    chat = rep["endpoints"]["chat"]
    rw = _row(chat, "fixed_router", chat["worst_case_estimate"]["rows"])["vs"][SONNET]["r"]
    st = rep["statement"]
    assert f"R = {rw:.3f}" in st  # the figure depends on the worst-case scenario
    assert "Measured on" not in st and "measured saving" not in st
    assert st.startswith("Overall PASS. Estimated on the chat test split")
    base = rpt.system_label(SONNET, cfg)
    assert f"an estimated saving of {1 - rw:.1%}" in st
    assert f"with that baseline ({base})" in st and "Estimate, not measured" in st
    md = rpt.render_markdown(rep)
    assert st in md and "a measured saving" not in md
    # No unconfirmed attempt: the billed figure is still called measured.
    st = build(cfg, world(0.5, "smart"))["statement"]
    assert "Measured on the chat test split" in st and "a measured saving of" in st


def _linked_world():
    """world() with each judge record linked to the answer it graded, and each judge
    ScoreRecord to the judge reply that parsed (as the harness writes them)."""
    calls, scores, rows = world(0.5, "smart", n_chat=10, n_code=4)
    out = []
    for c in calls:
        if c.role == "judge":
            m = c.call_id.split(":judge:")[1].rsplit(":", 1)[0]
            c = dataclasses.replace(c, target_call_id=f"{c.item_id}:{m}:answer:1")
        out.append(c)
    sc = []
    for s in scores:
        if s.grader == "judge":
            jid = f"{s.item_id}:{JUDGE}:judge:{s.model}:1" if s.model != AUTO else s.judge_call_id
            s = dataclasses.replace(s, judge_call_id=jid)
        sc.append(s)
    return out, sc, rows


def test_judge_replies_that_did_not_parse_are_counted_per_system_in_the_report(cfg):
    calls, scores, rows = _linked_world()
    assert set(rpt.judge_unparsed(calls, scores, "test").values()) == {0}
    # Haiku on chat-001: 2 replies that did not parse (a round's first reply and its parse
    # retry), then a later round whose reply parsed and is the one the ScoreRecord names.
    jid = f"chat-001:{JUDGE}:judge:{HAIKU}:"
    calls = [c for c in calls if not c.call_id.startswith(jid)]
    for n in (1, 2, 3):
        c = _call("chat-001", "chat", JUDGE, n, cost=0.02, tag=f":{HAIKU}")
        calls.append(dataclasses.replace(c, target_call_id=f"chat-001:{HAIKU}:answer:1"))
    scores = [dataclasses.replace(s, judge_call_id=f"{jid}3")
              if (s.item_id, s.model, s.grader) == ("chat-001", HAIKU, "judge") else s
              for s in scores]  # fmt: skip
    # Opus on chat-002: one unparsed reply, and one HTTP error (no reply: not counted).
    for n, st in ((2, "ok"), (3, "error")):
        c = _call("chat-002", "chat", JUDGE, n, cost=0.02, tag=f":{OPUS}", status=st,
                  http=529 if st == "error" else None, kind="http_529" if st == "error" else None)
        calls.append(dataclasses.replace(c, target_call_id=f"chat-002:{OPUS}:answer:1"))
    u = rpt.judge_unparsed(calls, scores, "test")
    assert u == {AUTO: 0, HAIKU: 2, OPUS: 1, SONNET: 0}
    assert rpt.judge_unparsed(calls, scores, "pilot") == {}  # per split
    rep = build(cfg, (calls, scores, rows))
    assert rep["counts"]["judge_unparsed"] == u
    md = rpt.render_markdown(rep)
    lab = rep["labels"]
    line = next(x for x in md.splitlines() if x.startswith("- judge replies that did not parse"))
    for m, n in u.items():
        assert f"{lab[m]} {n}" in line
    assert "per system" in line and "D15(d)" in line


def test_main_report_passes_the_stage_guard_state_to_the_report(cfg, tmp_path, monkeypatch):
    import json

    from ecoroute.m2 import replay as rp_mod
    from tests.test_m2_dryrun import m2_run

    state = tmp_path / "main.json"
    content = {"entries": {"m2-main-100:chat-010:openrouter/auto:answer:2":
                           {"status": "settled", "billed": "0.003"}}}  # fmt: skip
    state.write_text(json.dumps(content), encoding="utf-8")
    seen = {}

    def fake_report(*a, **kw):
        seen.update(kw)
        return {"endpoints": {"chat": {"outcome": "PASS"}, "code": {"outcome": "PASS"}},
                "overall": "PASS"}  # fmt: skip

    monkeypatch.setattr(rp_mod, "load_unchanged", lambda cfg, root: object())
    monkeypatch.setattr(rp_mod, "load_params", lambda path: {})
    monkeypatch.setattr(rpt, "report_from_run", fake_report)
    md = m2_run.ROOT / "reports" / "x.md"
    monkeypatch.setattr(rpt, "write_report", lambda *a, **k: (md, md.with_suffix(".json")))

    class Guard:
        def summary(self):
            return {"spent_usd": 0.0, "held_usd": 0.0, "max_usd": 5.0}

    code = m2_run._main_report(cfg, "main-100", tmp_path, [], {}, Guard(), state)
    assert code == 0
    assert seen["guard_state"] == content


# ---------------------------------------------------------------- round 2, task 24c


def _measured_only_as_not_measured(text):
    low = text.lower()
    return low.count("measured") == low.count("not measured")


def test_zero_scenario_saving_quoted_is_an_estimate_with_its_baseline_never_measured(cfg):
    calls, scores, rows = world(0.5, "smart")
    # Unconfirmed attempt on the F* baseline: its worst case lowers R, so the $0 scenario's R is
    # the larger one and is quoted; it rests on the attempt being $0, an assumption.
    calls.append(_timeout("chat-000", SONNET, worst=0.005))
    rep = build(cfg, (calls, scores, rows))
    chat = rep["endpoints"]["chat"]
    assert chat["scenarios_differ"] is True and rep["overall"] == "PASS"
    rz = _row(chat, "fixed_router")["vs"][SONNET]["r"]
    rw = _row(chat, "fixed_router", chat["worst_case_estimate"]["rows"])["vs"][SONNET]["r"]
    assert rz > rw
    st = rep["statement"]
    assert f"R = {rz:.3f}" in st and f"R = {rw:.3f}" not in st
    assert st.startswith("Overall PASS. Estimated on the chat test split (the $0 scenario")
    base = rpt.system_label(SONNET, cfg)
    assert f"an estimated saving of {1 - rz:.1%}" in st and f"with that baseline ({base})" in st
    assert "Estimate, not measured" in st and "at $0, an assumption" in st
    assert _measured_only_as_not_measured(st)
    assert st in rpt.render_markdown(rep)


@pytest.mark.parametrize(
    "extra",
    [
        [("chat-000", SONNET, 0.005)],  # $0 scenario quoted
        [("chat-000", HAIKU, 0.005)],  # worst-case scenario quoted
        [("chat-000", SONNET, 0.0)],  # unconfirmed, but both scenarios identical
        [("code-000", SONNET, 0.005)],  # unconfirmed on code only
        [("chat-001", HAIKU, 0.002), ("chat-002", SONNET, 0.002)],
    ],
)
def test_any_unconfirmed_attempt_statement_never_says_measured(cfg, extra):
    calls, scores, rows = world(0.5, "smart")
    for item, model, worst in extra:
        calls.append(_timeout(item, model, worst=worst))
    rep = build(cfg, (calls, scores, rows))
    assert sum(v["attempts"] for v in rep["counts"]["unconfirmed"].values()) > 0
    assert rep["overall"] == "PASS"  # the branch that quotes a figure
    st = rep["statement"]
    assert "R = " in st and "estimated saving" in st
    assert _measured_only_as_not_measured(st), st
