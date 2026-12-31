"""Milestone 2 task 10: the report (ecoroute.m2.report) and the end-to-end dry run.

Fake providers only (httpx MockTransport inside the dry run); sockets are blocked and counted. No
paid API, no key. The verdict fixtures (PASS, FAIL, INCONCLUSIVE) are synthetic records on the test
split; the dry-run report is marked DRY RUN / NOT A RESULT and written under tmp_path only.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import socket
from pathlib import Path

import pytest

from ecoroute.m2 import harness as hs
from ecoroute.m2 import replay as rp
from ecoroute.m2 import report as rpt
from ecoroute.m2.billing import SpendGuard
from ecoroute.m2.schema import (
    CallRecord,
    ConfigError,
    ScoreRecord,
    Usage,
    endpoint_verdict,
    load_config,
    overall_verdict,
)

ROOT = Path(__file__).resolve().parent.parent
HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"
MODELS = [HAIKU, SONNET, OPUS]
AUTO = "openrouter/auto"
SLUG = {HAIKU: "test/haiku", SONNET: "test/sonnet", OPUS: "test/opus"}
COST = {HAIKU: 0.001, SONNET: 0.01, OPUS: 0.02}
JUDGE = "google/gemini-4-carbon"
KEY_MARKERS = ("dry-run-key", "sk-ant", "sk-or", "API_KEY")
VENDORS = ("Anthropic", "OpenAI", "Google", "Claude", "Gemini", "GPT")


def _load_script():
    spec = importlib.util.spec_from_file_location("m2_run_t10", ROOT / "scripts" / "m2_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m2_run = _load_script()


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


class SpyEnv(dict):
    """An environment that records every key read (the dry run must read none)."""

    def __init__(self):
        super().__init__()
        self.read: list[str] = []

    def get(self, k, default=None):
        self.read.append(k)
        return super().get(k, default)

    def __getitem__(self, k):
        self.read.append(k)
        return super().__getitem__(k)


def sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def reports_hashes() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "reports").rglob("*")) if p.is_file()}  # fmt: skip


# ---------------------------------------------------------------- the end-to-end dry run


@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    before = reports_hashes()
    params_before = (ROOT / "configs" / "m2-fixed-router.yaml").exists()
    out = tmp_path_factory.mktemp("dry") / "d"
    env = SpyEnv()
    import contextlib
    import io

    buf = io.StringIO()
    mp = pytest.MonkeyPatch()
    seen = []

    def refuse(*a, **k):
        seen.append(1)
        raise OSError("network blocked in tests")

    mp.setattr(socket.socket, "connect", refuse)
    mp.setattr(socket, "create_connection", refuse)
    mp.setattr(socket, "getaddrinfo", refuse)
    mp.setattr(m2_run, "ANSWER_ROOT", out.parent)  # test-only answer root (a tmp dir)
    try:
        # $2: with D8's max_tokens one Opus or Auto code attempt reserves about $0.43 and the
        # four workers can hold up to about $1.4 at once (the fakes bill $0).
        with contextlib.redirect_stdout(buf):
            code = m2_run.main(["--dry-run", "--max-usd", "2", "--data-dir", str(out)], environ=env)
    finally:
        mp.undo()
    return {
        "code": code, "out": out, "stdout": buf.getvalue(), "env": env, "sockets": seen,
        "md": (out / "report-DRY-RUN.md").read_text(encoding="utf-8"),
        "json": json.loads((out / "report-DRY-RUN.json").read_text(encoding="utf-8")),
        "reports_before": before, "reports_after": reports_hashes(),
        "params_before": params_before,
        "params_after": (ROOT / "configs" / "m2-fixed-router.yaml").exists(),
    }  # fmt: skip


def test_dry_run_exits_0_bills_nothing_and_reads_no_key(dry):
    assert dry["code"] == 0, dry["stdout"]
    assert dry["sockets"] == []
    assert dry["env"].read == []  # no key variable is even looked at
    assert "dry run total billed $0.000000" in dry["stdout"]
    assert "report (DRY RUN, not a result)" in dry["stdout"]
    g = SpendGuard(2, dry["out"] / "guard_state.json", openrouter_fee_rate=0,
                   openrouter_fee_min_usd=0).summary()  # fmt: skip
    assert g["spent_usd"] == 0 and g["held_usd"] == 0
    assert dry["json"]["run_totals"]["billed_usd"] == 0


def test_dry_run_covers_tuning_tuner_answers_and_replay(dry):
    calls, scores = rpt.read_records(dry["out"] / "tune" / "records.jsonl")
    assert {c.split for c in calls} == {"tuning"} and {s.split for s in scores} == {"tuning"}
    assert not any(c.model == AUTO for c in calls)  # no Auto on tuning
    assert len(scores) == 5 * 3  # 3 chat + 2 code tuning items x 3 models
    params = rp.load_params(dry["out"] / "m2-fixed-router-DRY-RUN.yaml")
    assert params["tuning_items"] == {"chat": 3, "code": 2}
    calls, scores = rpt.read_records(dry["out"] / "records.jsonl")
    assert {c.split for c in calls} == {"pilot"}
    assert any(c.model == AUTO for c in calls)
    rows = dry["json"]["endpoints"]["chat"]["rows"]
    assert [r["system"] for r in rows] == [*MODELS, AUTO, "unchanged_router", "fixed_router"]
    for ep in ("chat", "code"):
        for item in dry["json"]["items"][ep]:
            assert set(item["choice"]) == {"fixed_router", "unchanged_router"}
            assert set(item["choice"].values()) <= set(MODELS)


def test_dry_run_report_is_marked_and_written_outside_reports(dry):
    md, js = dry["md"], dry["json"]
    assert md.startswith("# DRY RUN / NOT A RESULT")
    assert rpt.DRY_RUN_BANNER in md
    assert js["dry_run"] is True and js["not_a_result"] is True
    assert "DRY RUN" in js["statement"] and "No saving of any kind is claimed" in js["statement"]
    assert dry["reports_after"] == dry["reports_before"]  # reports/ untouched
    assert dry["params_after"] == dry["params_before"]  # configs/ untouched
    assert not dry["out"].resolve().is_relative_to((ROOT / "reports").resolve())


def test_dry_run_report_has_rows_cis_verdict_mde_hash_prices_deviations(dry):
    md, js = dry["md"], dry["json"]
    # The Always Haiku 5.5 row, in both endpoint tables (twice each: results and D/R tables).
    assert sum(1 for x in md.splitlines() if x.startswith("| Always Haiku 5.5 |")) == 4
    for label in ("Always Sonnet 5.6", "Always Opus 5.6", "OpenRouter Auto",
                  "Unchanged router", "Fixed router (E, primary"):  # fmt: skip
        assert f"| {label}" in md
    # CIs: quality differences with their 90% interval; the ratio is undefined at $0.
    assert "[90% CI]" in md and "+0.000 [+0.000, +0.000]" in md
    assert "undefined (not computed)" in md
    for ep in ("chat", "code"):
        e = js["endpoints"][ep]
        assert e["outcome"] == rpt.NOT_COMPUTED and "cost ratio undefined" in e["outcome_note"]
        assert e["f_star"] == HAIKU  # schema.select_reference on the D CIs
        assert all(len(v["d_ci"]) == 2 for r in e["rows"] for v in r["vs"].values())
    # Verdict section, per endpoint and overall.
    assert "## Verdict" in md and "**Overall verdict: NOT COMPUTED**" in md
    assert "| chat (primary) | Always Haiku 5.5 |" in md
    # MDE at the run's actual size.
    assert "MDE at this run's size (n = 1" in md
    assert js["endpoints"]["chat"]["mde"]["assumed"][0]["mde"] == pytest.approx(2.487 * 0.5)
    # Protocol hash = the protocol file as it is now.
    proto = hashlib.sha256((ROOT / "docs" / "m2-protocol.md").read_bytes()).hexdigest()
    assert js["protocol"]["sha256"] == proto and proto in md
    # Price sources with their check dates.
    cat = load_config(ROOT / "configs" / "m2.yaml")["_catalog_entries"]
    for m in MODELS:
        assert f"| {cat[m]['prices_checked']} | {cat[m]['price_source']} |" in md
    assert f"| {hs.JUDGE_PRICES['prices_checked']} | {hs.JUDGE_PRICES['price_source']} |" in md
    # Every dated deviation of the protocol, D1 to D7 at least.
    ids = [d["id"] for d in js["deviations"]]
    assert ids[:7] == [f"D{i}" for i in range(1, 8)]
    for d in js["deviations"]:
        assert f"- {d['id']}, {d['date']}: " in md
    # Counts of ungraded and hard-stopped calls; known limits.
    assert "hard-stopped calls 0" in md and "pending requests or grades: 0" in md
    assert "## Known limits" in md and len(js["known_limits"]) >= 4


def test_dry_run_report_has_no_prompt_answer_or_key_text(dry):
    texts = [it.text for it in hs.dry_run_items()] + [it.text for it in rpt.dry_run_tuning_items()]
    texts += [hs.DRY_RUN_CODE, "def add", "reply with one word", '"reason": "dry run"']
    blob = dry["md"] + json.dumps(dry["json"])
    for t in texts:
        assert t not in blob
    for k in KEY_MARKERS:
        assert k not in blob
    # Items appear by id and sha256 only.
    chat = dry["json"]["items"]["chat"][0]
    assert set(chat) == {"item_id", "item_sha256", "q", "billed_usd", "choice",
                         "unconfirmed_worst_case_usd_estimate"}
    assert chat["item_sha256"] == hs.dry_run_items()[0].sha256


def test_dry_run_billed_and_estimate_labels(dry):
    md, js = dry["md"], dry["json"]
    assert "Every cost in the result tables is **billed**" in md
    assert "| system | n | mean q | billed total | billed per item |" in md
    for line in md.splitlines():
        if line.startswith(("| Always", "| Fixed", "| Unch", "| OpenRouter")):
            assert "estimate" not in line  # no estimate in a result row
        if "estimate" in line:
            # Only the held worst case (labelled, with its basis) or the no-estimate statement.
            assert ("No cost in a result is an estimate" in line
                    or "(estimate, worst case of attempts whose billing is unconfirmed" in line)
    assert js["run_totals"]["held_label"].startswith("estimate")
    for e in js["endpoints"].values():
        for r in e["rows"]:
            assert "billed_total_usd" in r and not any("estimate" in k for k in r)


def test_dry_run_report_statement_has_no_vendor_branding(dry):
    for v in VENDORS:
        assert v not in dry["json"]["statement"]


# ---------------------------------------------------------------- verdict fixtures


def _call(item, ep, model, attempt=1, *, cost, status="ok", http=None, kind=None, split="test",
          tag=""):
    prov = "openrouter" if model in (AUTO, JUDGE) else "anthropic"
    role = "judge" if model == JUDGE else "answer"
    usage = None if status == "timeout_unconfirmed" else Usage(100, 50)
    kw = {}
    if usage is not None:
        kw.update(usage=usage, usage_source=f"{prov}.usage", cost_usd=cost)
        if prov == "openrouter":
            kw["provider_cost_usd"] = cost
    if status == "ok" and role == "answer":
        kw["answer_sha256"] = sha(f"answer {model} {item}")
    if model == AUTO and status == "ok":
        kw["served_model"] = SLUG[SONNET]
    if role == "judge":
        kw["target_call_id"] = f"{item}:x"
    return CallRecord(
        run_id="fixture", call_id=f"{item}:{model}:{role}{tag}:{attempt}", item_id=item,
        item_sha256=sha(f"prompt {item}"), split=split, endpoint=ep, role=role, provider=prov,
        model=model, attempt=attempt, status=status, started_at="2026-12-30T00:00:00Z",
        prices_checked="2026-12-29", worst_case_usd=0.05, http_status=http, error_kind=kind, **kw,
    )  # fmt: skip


def _score(item, ep, model, q, split="test"):
    if q is None:
        return ScoreRecord("fixture", item, split, ep, model, "ungraded", None)
    if ep == "code":
        return ScoreRecord("fixture", item, split, ep, model, "tests", float(q))
    raw = round(q * 9) + 1
    return ScoreRecord("fixture", item, split, ep, model, "judge", (raw - 1) / 9, raw, f"j-{item}")


def world(easy_frac: float, e_policy: str, n_chat: int = 40, n_code: int = 20,
          ungraded: tuple[str, str] | None = None, retry: str | None = None,
          code: tuple[float, str] | None = None):  # fmt: skip
    """Synthetic test-split records. Easy items: every model is good. Hard items: Haiku fails,
    Sonnet and Opus are good. E ("smart") picks Haiku on easy items and Sonnet on hard ones;
    E ("opus") always picks Opus. The unchanged router always picks Opus; Auto serves Sonnet.
    `code` = (easy_frac, e_policy) for the code endpoint only (default: the chat ones)."""
    calls, scores = [], []
    rows = {"fixed_router": [], "unchanged_router": []}
    code_frac, code_policy = code or (easy_frac, e_policy)
    for ep, n, good, frac, policy in (("chat", n_chat, 8 / 9, easy_frac, e_policy),
                                      ("code", n_code, 1.0, code_frac, code_policy)):  # fmt: skip
        k = round(frac * n)
        for i in range(n):
            item, easy = f"{ep}-{i:03d}", i < k
            q = {HAIKU: good if easy else 0.0, SONNET: good, OPUS: good}
            for m in MODELS:
                if retry == item:
                    calls.append(_call(item, ep, m, 1, cost=0.0005, status="error", http=529,
                                       kind="http_529"))  # fmt: skip
                calls.append(_call(item, ep, m, 2 if retry == item else 1, cost=COST[m]))
                qq = None if ungraded == (item, m) else q[m]
                scores.append(_score(item, ep, m, qq))
                if ep == "chat":
                    calls.append(_call(item, ep, JUDGE, cost=0.02, tag=f":{m}"))
            calls.append(_call(item, ep, AUTO, cost=COST[SONNET]))
            scores.append(_score(item, ep, AUTO, q[SONNET]))
            pick = (HAIKU if easy else SONNET) if policy == "smart" else OPUS
            for name, m in (("fixed_router", pick), ("unchanged_router", OPUS)):
                qq = 0.0 if ungraded == (item, m) else q[m]
                cost = COST[m] + (0.0005 if retry == item else 0.0)
                rows[name].append(rp.Row(item, ep, m, qq, cost, sha(f"answer {m} {item}")))
    return calls, scores, rows


def build(cfg, w, **kw):
    calls, scores, rows = w
    return rpt.build_report(cfg, calls, scores, rows, split="test", run_id="m2-fixture",
                            protocol_path=ROOT / "docs" / "m2-protocol.md",
                            guard_summary={"spent_usd": 1.0, "held_usd": 0.0, "max_usd": 5.0},
                            judge_prices=hs.JUDGE_PRICES, **kw)  # fmt: skip


def check_rule_from_schema(rep):
    """The report's outcome is exactly schema.endpoint_verdict / overall_verdict on its CIs."""
    order = rep["pass_rule"]["fixed_order"]
    outs = {}
    for ep, e in rep["endpoints"].items():
        prim = next(r for r in e["rows"] if r["system"] == e["primary"])
        d = {f: tuple(prim["vs"][f]["d_ci"]) for f in order}
        r = {f: tuple(prim["vs"][f]["r_ci"]) for f in order}
        f_star, outcome = endpoint_verdict(d, r, order)
        assert (e["f_star"], e["outcome"]) == (f_star, outcome)
        outs[ep] = outcome
    assert rep["overall"] == overall_verdict(outs["chat"], outs["code"])


def test_pass_fixture(cfg):
    rep = build(cfg, world(0.5, "smart"))
    check_rule_from_schema(rep)
    chat = rep["endpoints"]["chat"]
    assert chat["f_star"] == SONNET  # Haiku is shown worse than E by more than delta
    assert chat["outcome"] == "PASS" and rep["endpoints"]["code"]["outcome"] == "PASS"
    assert rep["overall"] == "PASS"
    e = next(r for r in chat["rows"] if r["system"] == "fixed_router")
    assert e["vs"][SONNET]["r"] == pytest.approx((20 * 0.001 + 20 * 0.01) / (40 * 0.01))
    assert e["vs"][SONNET]["r_ci"][1] <= 0.75
    st = rep["statement"]
    assert st.startswith("Overall PASS") and "against Always Sonnet 5.6" in st
    assert "No savings figure is claimed for code" in st and "90% CI" in st
    md = rpt.render_markdown(rep)
    assert "**Overall verdict: PASS**" in md and "| chat (primary) | Always Sonnet 5.6 |" in md
    # always shown, though F* is Sonnet
    assert sum(1 for x in md.splitlines() if x.startswith("| Always Haiku 5.5 |")) == 4


def test_fail_fixture(cfg):
    rep = build(cfg, world(0.5, "opus"))
    check_rule_from_schema(rep)
    chat = rep["endpoints"]["chat"]
    assert chat["f_star"] == SONNET  # Haiku shown worse than E; E costs twice Sonnet
    assert chat["outcome"] == "FAIL" and rep["overall"] == "FAIL"
    st = rep["statement"]
    assert st.startswith("Overall FAIL") and "No saving is claimed" in st
    assert "R = " not in st
    assert "**Overall verdict: FAIL**" in rpt.render_markdown(rep)


def test_inconclusive_fixture(cfg):
    # 30% easy items on 20 chat items: R against Sonnet is about 0.73 with a CI across 0.75.
    rep = build(cfg, world(0.3, "smart", n_chat=20, n_code=10))
    check_rule_from_schema(rep)
    chat = rep["endpoints"]["chat"]
    assert chat["f_star"] == SONNET
    lo, hi = next(r for r in chat["rows"] if r["system"] == "fixed_router")["vs"][SONNET]["r_ci"]
    assert lo <= 0.75 < hi
    assert chat["outcome"] == "INCONCLUSIVE" and rep["overall"] == "INCONCLUSIVE"
    assert rep["statement"].startswith("Overall INCONCLUSIVE: no savings claim is made")
    for v in VENDORS:
        assert v not in rep["statement"]


# Mixed outcomes: chat is primary; code can only block a pass by failing (protocol section 10).
# Expected overall written out by hand, and checked against schema.overall_verdict too.
MIXED = [
    # (chat easy_frac, policy, n_chat), (code easy_frac, policy, n_code), chat, code, overall
    ((0.5, "smart", 40), (0.5, "opus", 20), "PASS", "FAIL", "FAIL"),
    ((0.3, "smart", 20), (0.5, "smart", 20), "INCONCLUSIVE", "PASS", "INCONCLUSIVE"),
    ((0.5, "smart", 40), (0.3, "smart", 10), "PASS", "INCONCLUSIVE", "PASS"),
]


@pytest.mark.parametrize(("chat_w", "code_w", "chat_o", "code_o", "overall"), MIXED)
def test_mixed_chat_and_code_outcomes(cfg, chat_w, code_w, chat_o, code_o, overall):
    assert overall_verdict(chat_o, code_o) == overall  # the table follows the protocol rule
    rep = build(cfg, world(chat_w[0], chat_w[1], n_chat=chat_w[2], n_code=code_w[2],
                           code=code_w[:2]))  # fmt: skip
    check_rule_from_schema(rep)
    assert rep["endpoints"]["chat"]["outcome"] == chat_o
    assert rep["endpoints"]["code"]["outcome"] == code_o
    assert rep["overall"] == overall
    st, md = rep["statement"], rpt.render_markdown(rep)
    assert st.startswith(f"Overall {overall}") and f"**Overall verdict: {overall}**" in md
    if overall == "PASS":  # the savings statement is there only on an overall PASS
        assert "measured saving of" in st and "R = " in st and "90% CI" in st
    else:
        assert "measured saving" not in st and "R = " not in st
        assert "measured saving" not in md


def test_costs_are_billed_answer_attempts(cfg):
    w = world(0.5, "smart", retry="chat-001")
    rep = build(cfg, w)
    chat = rep["endpoints"]["chat"]
    son = next(r for r in chat["rows"] if r["system"] == SONNET)
    # Billed: every answer attempt (the failed 529 attempt too); judge cost in no system's cost.
    assert son["billed_total_usd"] == pytest.approx(40 * 0.01 + 0.0005)
    assert son["retries"] == 1 and son["ungraded"] == 0
    assert son["mean_q"] == pytest.approx(8 / 9)
    k = rep["counts"]
    assert k["pending"] == 0
    assert k["judge_billed_usd"] == pytest.approx(40 * 3 * 0.02)
    assert k["http_errors"] == 3 and k["retries"] == 3 and k["hard_stopped"] == 0
    md = rpt.render_markdown(rep)
    assert "pending requests or grades: 0" in md and "hard-stopped calls 0" in md


def test_ungraded_score_is_pending_and_refuses_the_report(cfg):
    # D15(c): an `ungraded` ScoreRecord (older code) is pending, never q = 0.
    w = world(0.5, "smart", ungraded=("chat-030", SONNET))
    with pytest.raises(rpt.ReportError, match="pending"):
        build(cfg, w)


def test_unconfirmed_timeout_is_counted_in_both_scenarios(cfg):
    # D14 (replaces the old refusal): the report is built; the attempt is $0 in one scenario and
    # its worst case (an estimate) in the other.
    calls, scores, rows = world(0.5, "smart")
    calls.append(_call("chat-005", "chat", HAIKU, 2, cost=None, status="timeout_unconfirmed",
                       kind="timeout"))  # fmt: skip
    rep = build(cfg, (calls, scores, rows))
    chat = rep["endpoints"]["chat"]
    assert chat["scenarios_differ"] is True
    hz = next(r for r in chat["rows"] if r["system"] == HAIKU)
    hw = next(r for r in chat["worst_case_estimate"]["rows"] if r["system"] == HAIKU)
    assert hw["billed_total_usd"] - hz["billed_total_usd"] == pytest.approx(0.05)
    assert hz["timeouts_unconfirmed"] == 1 == hw["timeouts_unconfirmed"]
    u = rep["counts"]["unconfirmed"]["answer"]
    assert u["attempts"] == 1 and u["worst_case"]["usd_estimate"] == pytest.approx(0.05)
    md = rpt.render_markdown(rep)
    assert "unconfirmed at worst case (estimate)" in md and "Worst-case scenario (estimate" in md


def test_router_rows_must_match_saved_outcomes(cfg):
    calls, scores, rows = world(0.5, "smart")
    r0 = rows["fixed_router"][0]
    rows["fixed_router"][0] = rp.Row(r0.item_id, r0.endpoint, r0.model, r0.q, 0.0, None)
    with pytest.raises(rpt.ReportError, match="differs"):
        build(cfg, (calls, scores, rows))


def test_hard_stopped_calls_are_counted(cfg):
    calls, scores, rows = world(0.5, "smart")
    calls.append(_call("chat-002", "chat", JUDGE, 2, cost=0.03, status="error",
                       kind="judge_reasoning_over_bound"))  # fmt: skip
    rep = build(cfg, (calls, scores, rows))
    assert rep["counts"]["hard_stopped"] == 1
    assert "hard-stopped calls 1" in rpt.render_markdown(rep)


def test_settings_only_from_load_config_and_results_on_test_only(cfg):
    w = world(0.5, "smart")
    raw = {k: v for k, v in copy.deepcopy(cfg).items() if k != "_catalog_entries"}
    with pytest.raises((ConfigError, KeyError)):
        rpt.build_report(raw, *w, split="test", run_id="x",
                         protocol_path=ROOT / "docs" / "m2-protocol.md")  # fmt: skip
    with pytest.raises(rpt.ReportError, match="test split only"):
        rpt.build_report(cfg, *w, split="pilot", run_id="x",
                         protocol_path=ROOT / "docs" / "m2-protocol.md")  # fmt: skip


def test_mde_uses_the_runs_actual_size(cfg):
    rep = build(cfg, world(0.5, "smart"))
    m = rep["endpoints"]["chat"]["mde"]
    assert m["n"] == 40
    assert [a["mde"] for a in m["assumed"]] == pytest.approx([2.487 * s / 40**0.5
                                                             for s in (0.5, 0.3, 0.25)])
    assert m["measured_e_vs_f_star"]["mde"] >= 0
    c = rep["endpoints"]["code"]["mde"]
    assert c["n"] == 20 and c["assumed"][0]["mde"] == pytest.approx(2.487 * 0.5**0.5 / 20**0.5)


def test_write_report_files_and_dry_run_refused_under_reports(cfg, tmp_path):
    rep = build(cfg, world(0.5, "smart"))
    reports = tmp_path / "reports"  # a tmp stand-in for reports/: a broken refusal writes here
    md, js = rpt.write_report(rep, tmp_path / "main", "main-100-2026-12-30", reports)
    assert md.name == "main-100-2026-12-30.md" and json.loads(js.read_text())["overall"] == "PASS"
    dry = dict(rep, dry_run=True, not_a_result=True)
    target = reports / "m2" / "never-created"
    with pytest.raises(rpt.ReportError, match="never goes under reports"):
        rpt.write_report(dry, target, "x", reports)
    assert not reports.exists()
    md, _ = rpt.write_report(dry, tmp_path / "dry", "x", reports)
    assert md.name == "x-DRY-RUN.md"


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")) if root.exists() else []


@pytest.mark.parametrize("where", ["reports/m2/dr", "reports", "elsewhere", "m2/../outside"])
def test_dry_run_refuses_a_data_dir_under_reports_or_outside_data_m2(
    tmp_path, monkeypatch, capsys, where
):
    # tmp stand-ins for data/m2/ and reports/: a broken refusal never touches the real repo.
    monkeypatch.setattr(m2_run, "ANSWER_ROOT", tmp_path / "m2")
    monkeypatch.setattr(m2_run, "REPORTS_ROOT", tmp_path / "reports")
    real_reports = reports_hashes()
    env = SpyEnv()
    data_dir = tmp_path / where
    code = m2_run.main(["--dry-run", "--max-usd", "1", "--data-dir", str(data_dir)], environ=env)
    out = capsys.readouterr().out
    assert code == hs.EXIT_USAGE and out.startswith("refused:")
    assert ("never be under reports/" in out) == where.startswith("reports")
    assert "dry run," not in out and env.read == []  # no stage ran, no key read
    assert _tree(tmp_path) == []  # nothing written anywhere, not even the directory
    assert reports_hashes() == real_reports


def test_dry_run_refuses_a_state_file_under_reports(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m2_run, "ANSWER_ROOT", tmp_path / "m2")
    monkeypatch.setattr(m2_run, "REPORTS_ROOT", tmp_path / "reports")
    code = m2_run.main(["--dry-run", "--max-usd", "1", "--data-dir", str(tmp_path / "m2" / "d"),
                        "--state", str(tmp_path / "reports" / "s.json")], environ=SpyEnv())
    assert code == hs.EXIT_USAGE and "state file must never be under reports/" in (
        capsys.readouterr().out)
    assert _tree(tmp_path) == []


def test_real_reports_dir_is_refused_for_the_dry_run():
    # The real roots, checked without running anything.
    assert m2_run.output_refusal(ROOT / "reports" / "m2" / "dr", None)
    assert m2_run.output_refusal(ROOT / "data" / "m2" / "dryrun" / "x",
                                 ROOT / "reports" / "s.json")  # fmt: skip
    assert m2_run.output_refusal(ROOT / "data" / "m2" / "dryrun" / "x", None) is None


def test_model_labels_and_deviations_parser():
    assert rpt.model_label(HAIKU) == "Haiku 5.5" and rpt.model_label(OPUS) == "Opus 5.6"
    text = "**D9, 2027-01-02: something new (section 5).** Made after ...\n"
    assert rpt.deviations(text) == [
        {"id": "D9", "date": "2027-01-02", "title": "something new (section 5)."}
    ]


# ---------------------------------------------------------------- main stage wiring


def test_main_prerequisites_listed(cfg, tmp_path, monkeypatch):
    c = copy.deepcopy(cfg)
    c["systems"]["fixed_router"]["tuned_params"] = "configs/does-not-exist.yaml"
    c["systems"]["unchanged_router"]["artifact"] = "artifacts/does-not-exist.pt"
    out = m2_run._main_prerequisites(c)
    assert len(out) == 2 and "does-not-exist.yaml is missing" in out[0]


def test_main_refuses_before_any_call_without_report_prerequisites(monkeypatch, capsys):
    monkeypatch.setattr(hs, "stage_blockers", lambda *a, **k: [])
    monkeypatch.setattr(m2_run, "_main_prerequisites", lambda cfg: ["tuned params missing"])
    env = SpyEnv()
    code = m2_run.main(["--main", "--size", "100", "--max-usd", "5", "--state",
                        str(ROOT / "data" / "m2" / "guard" / "never.json")], environ=env)  # fmt: skip
    assert code == hs.EXIT_REFUSED
    assert "the main stage's report needs" in capsys.readouterr().out
    assert env.read == []  # refused before any key is read
    assert not (ROOT / "data" / "m2" / "guard" / "never.json").exists()


def test_dry_run_shows_the_d8_worst_case_basis_and_judge_unparsed_counts(dry):
    # D8: the reserved max_tokens include thinking: chat 16,000, code 21,333 (never 2,048/4,096).
    assert "chat 16,000 / code 21,333" in hs.WORST_BASIS and "thinking included" in hs.WORST_BASIS
    assert "2,048" not in hs.WORST_BASIS and "4,096" not in hs.WORST_BASIS
    assert f"({hs.WORST_BASIS})" in dry["stdout"]
    assert "2,048" not in dry["stdout"] and "4,096" not in dry["stdout"]
    # D15(d): the judge replies that did not parse, per system (the fakes always parse).
    u = dry["json"]["counts"]["judge_unparsed"]
    assert u and set(u.values()) == {0}
    assert "- judge replies that did not parse (D15(d)" in dry["md"]
