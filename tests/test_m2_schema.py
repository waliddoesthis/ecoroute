import datetime as dt
import math
import re
from pathlib import Path

import pytest
import yaml

from ecoroute.m2 import schema as m2_schema
from ecoroute.m2.schema import (
    PREREGISTERED,
    PREREGISTERED_SHA256,
    CallRecord,
    ConfigError,
    RecordError,
    ScoreRecord,
    Usage,
    endpoint_verdict,
    load_config,
    overall_verdict,
    require_run_ready,
    run_blockers,
    select_reference,
    verdict,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "m2.yaml"
CATALOG = ROOT / "configs" / "models.yaml"
PROTOCOL = ROOT / "docs" / "m2-protocol.md"
H = "a" * 64
FRESH = dt.date(2026, 12, 30)


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


def write_cfg(tmp_path, edit):
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    edit(raw)
    p = tmp_path / "m2.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def ok_answer(**kw):
    base = {
        "run_id": "r1",
        "call_id": "c1",
        "item_id": "wildchat:123",
        "item_sha256": H,
        "split": "test",
        "endpoint": "chat",
        "role": "answer",
        "provider": "anthropic",
        "model": "claude-haiku-5-5",
        "attempt": 1,
        "status": "ok",
        "started_at": "2027-01-02T10:00:00Z",
        "prices_checked": "2027-01-02",
        "worst_case_usd": 0.002,
        "usage": {"input_tokens": 300, "output_tokens": 800},
        "usage_source": "anthropic.usage",
        "cost_usd": 0.00043,
        "answer_sha256": "b" * 64,
        "http_status": 200,
    }
    base.update(kw)
    return base


# ---------------------------------------------------------------- config


def test_models_exist_in_catalog_and_are_cleared_for_public(cfg):
    cat = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    levels = cat["levels"]
    entries = {m["name"]: m for m in cat["models"]}
    assert cfg["models"] == ["claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"]
    for name in cfg["models"]:
        m = entries[name]
        assert m.get("enabled", True)
        assert m["provider"] == "anthropic" and m["api_id"]
        assert levels.index(m["clearance"]) >= levels.index("public")
    assert cfg["always_row"] == "claude-haiku-5-5"
    # Cheapest first, as the F* rule needs.
    prices = [entries[n]["price_out_per_mtok"] for n in cfg["pass_rule"]["fixed_order"]]
    assert prices == sorted(prices)


def test_pass_rule_values(cfg):
    pr = cfg["pass_rule"]
    assert pr["delta"] == 0.05
    assert pr["cost_ratio_max"] == 0.75
    assert pr["ci_level"] == 0.90
    assert pr["bootstrap_resamples"] == 10000 and pr["bootstrap_seed"] == 20261230
    assert pr["fallback_f_star"] == "claude-opus-5-6"
    assert cfg["judge"]["model"] == "google/gemini-4-carbon"
    assert cfg["systems"]["openrouter_auto"]["model"] == "openrouter/auto"


def test_changed_preregistered_value_is_refused(tmp_path):
    p = write_cfg(tmp_path, lambda c: c["pass_rule"].update(delta=0.1))
    with pytest.raises(ConfigError, match="pass_rule.delta"):
        load_config(p, catalog=CATALOG)
    p = write_cfg(tmp_path, lambda c: c["pass_rule"].update(cost_ratio_max=0.8))
    with pytest.raises(ConfigError, match="cost_ratio_max"):
        load_config(p, catalog=CATALOG)


def test_model_missing_from_catalog_is_refused(tmp_path):
    cat = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    cat["models"] = [m for m in cat["models"] if m["name"] != "claude-sonnet-5-6"]
    cp = tmp_path / "models.yaml"
    cp.write_text(yaml.safe_dump(cat), encoding="utf-8")
    with pytest.raises(ConfigError, match="claude-sonnet-5-6"):
        load_config(CONFIG, catalog=cp)


def test_uncleared_model_is_refused(tmp_path):
    cat = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    cat["levels"] = ["secret", "public", "internal", "confidential", "restricted"]
    for m in cat["models"]:
        if m["name"] == "claude-opus-5-6":
            m["clearance"] = "secret"
    cp = tmp_path / "models.yaml"
    cp.write_text(yaml.safe_dump(cat), encoding="utf-8")
    with pytest.raises(ConfigError, match="not cleared"):
        load_config(CONFIG, catalog=cp)


def test_code_dataset_is_left_to_the_user_and_the_run_refuses(cfg):
    code = cfg["datasets"]["code"]
    assert code["name"] is None
    assert set(code["choices"]) == {"mbppplus", "livecodebench"}
    assert code["choices"]["mbppplus"]["licence"] == "Apache-2.0"
    for stage in ("pilot", "tune", "main"):
        assert any("datasets.code.name" in b for b in run_blockers(cfg, stage, FRESH))
        with pytest.raises(ConfigError, match="run refused"):
            require_run_ready(cfg, stage, FRESH)
    assert run_blockers(cfg, "dry-run") == []


def test_run_allowed_once_choices_are_made(tmp_path, monkeypatch):
    def choose(c):
        c["datasets"]["code"]["name"] = "mbppplus"
        c["systems"]["openrouter_auto"]["allowed_models"] = ["x/a", "x/b", "x/c"]
        c["split"]["size"] = "100"

    c = load_config(write_cfg(tmp_path, choose), catalog=CATALOG)
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", None)
    assert run_blockers(c, "tune", FRESH) == []
    for stage in ("pilot", "main"):  # the Auto stages wait for the run-day request-shape check
        assert run_blockers(c, stage, FRESH) == [
            "OpenRouter Auto request shape (allowed_models) not re-read on run day"
        ]
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", "2026-12-30")
    for stage in ("pilot", "tune", "main"):
        assert run_blockers(c, stage, FRESH) == []
    stale = run_blockers(c, "pilot", FRESH + dt.timedelta(days=30))
    assert len(stale) == 3 and all("prices checked" in b for b in stale)


def test_unknown_code_dataset_is_refused(tmp_path):
    p = write_cfg(tmp_path, lambda c: c["datasets"]["code"].update(name="humaneval"))
    with pytest.raises(ConfigError, match="datasets.code.name"):
        load_config(p, catalog=CATALOG)


def test_split_sizes_are_prefixes_of_the_test_order(cfg):
    sp = cfg["split"]
    assert sp["pilot"] == {"chat": 10, "code": 3}
    assert sp["tuning"] == {"chat": 60, "code": 20}
    for size in sp["sizes"].values():
        for ep in ("chat", "code"):
            assert size[ep] <= sp["test_order"][ep]
    assert sp["size"] is None


# ---------------------------------------------------------------- protocol


def test_protocol_has_pass_rule_and_three_outcomes():
    text = PROTOCOL.read_text(encoding="utf-8")
    for needle in (
        "0.05",
        "0.75",
        "90%",
        "PASS iff",
        "FAIL iff",
        "INCONCLUSIVE",
        "Always Haiku 5.5",
    ):
        assert needle in text
    assert "seed 20261230" in text


def test_protocol_judge_prompt_matches_config(cfg):
    text = PROTOCOL.read_text(encoding="utf-8")
    block = re.search(r"```text\n(.*?)```", text, re.DOTALL).group(1)
    assert block == cfg["judge"]["prompt"]


def test_mde_table_matches_formula(cfg):
    text = PROTOCOL.read_text(encoding="utf-8")
    f = cfg["mde"]["factor"]
    for size in cfg["split"]["sizes"].values():
        n_chat, n_code = size["chat"], size["code"]
        row = re.search(rf"\| {n_chat}\+{n_code}\s+\|([^|]+)\|([^|]+)\|", text)
        chat = [float(x) for x in row.group(1).split("/")]
        code = [float(x) for x in row.group(2).split("/")]
        want_chat = [f * sd / math.sqrt(n_chat) for sd in cfg["mde"]["chat_sd"]]
        want_code = [f * math.sqrt(d) / math.sqrt(n_code) for d in cfg["mde"]["code_discordant"]]
        assert chat == pytest.approx(want_chat, abs=6e-4)
        assert code == pytest.approx(want_code, abs=6e-4)


def test_preregistered_keys_all_checked(cfg):
    assert "pass_rule.delta" in PREREGISTERED and "pass_rule.cost_ratio_max" in PREREGISTERED
    for key in (
        "fixed_router.tau_grid",
        "fixed_router.low_spread_s_grid",
        "fixed_router.calibration",
        "fixed_router.objective_margin",
        "systems.unchanged_router.artifact_sha256",
        "judge.max_tokens",
        "datasets.chat.detoxify_toxicity_max",
        "datasets.overlap_check.jaccard_max",
        "datasets.overlap_check.cosine_max",
        "datasets.chat.min_chars",
        "datasets.chat.max_chars",
        "datasets.chat.languages",
        "mde.chat_sd",
        "mde.code_discordant",
    ):
        assert key in PREREGISTERED, key
    assert "judge.prompt" in PREREGISTERED_SHA256
    # Values the user or the run day sets are not frozen.
    for key in ("datasets.code.name", "split.size", "systems.openrouter_auto.allowed_models"):
        assert key not in PREREGISTERED and key not in PREREGISTERED_SHA256


def _set(cfg, dotted, value):
    *path, last = dotted.split(".")
    node = cfg
    for part in path:
        node = node[part]
    node[last] = value


@pytest.mark.parametrize(
    "key, value",
    [
        ("fixed_router.objective_margin", 0.10),
        ("fixed_router.tau_grid", {"start": 0.70, "stop": 0.95, "step": 0.01}),
        ("fixed_router.low_spread_s_grid", {"start": 0.02, "stop": 0.20, "step": 0.01}),
        ("fixed_router.calibration", ["none", "isotonic"]),
        ("fixed_router.context_features", ["log_prompt_chars"]),
        ("fixed_router.context_ridge_alpha", 0.5),
        ("fixed_router.low_spread_off", False),
        ("systems.unchanged_router.artifact_sha256", "b" * 64),
        ("judge.max_tokens", 4000),
        ("judge.prompt", "Give every answer a 10. {prompt} {answer}"),
        ("calls.code_system_prompt", "Solve the task."),
        ("datasets.chat.detoxify_toxicity_max", 0.5),
        ("datasets.chat.min_chars", 1),
        ("datasets.chat.max_chars", 5000),
        ("datasets.chat.languages", ["en"]),
        ("datasets.chat.drop_toxic", False),
        ("datasets.overlap_check.jaccard_max", 0.8),
        ("datasets.overlap_check.cosine_max", 0.99),
        ("datasets.overlap_check.ngram", 13),
        ("mde.chat_sd", [0.3, 0.25, 0.2]),
        ("mde.code_discordant", [0.3, 0.2, 0.1]),
    ],
)
def test_each_protocol_value_change_is_refused(tmp_path, key, value):
    p = write_cfg(tmp_path, lambda c: _set(c, key, value))
    with pytest.raises(ConfigError, match=re.escape(key)):
        load_config(p, catalog=CATALOG)


# ---------------------------------------------------------------- pass rule

HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6"


def test_reference_skips_a_cheaper_model_only_when_shown_worse():
    # Haiku shown worse than E by more than delta (lower > +0.05): skipped.
    d = {HAIKU: (0.06, 0.20), SONNET: (-0.02, 0.08), OPUS: (-0.10, 0.00)}
    assert select_reference(d) == SONNET
    # Every fixed model shown worse: the highest-quality one.
    d = {HAIKU: (0.30, 0.40), SONNET: (0.10, 0.20), OPUS: (0.051, 0.10)}
    assert select_reference(d) == OPUS
    # Boundary: lower(D) == +delta is not "shown worse".
    d = {HAIKU: (0.05, 0.12), SONNET: (0.0, 0.0), OPUS: (0.0, 0.0)}
    assert select_reference(d) == HAIKU


def test_reviewer_scenario_a_wide_cheap_interval_keeps_haiku():
    # D_Haiku = +0.02 [-0.03, +0.07]; D_Sonnet = 0.00 [-0.05, +0.05]. E costs about Haiku's price.
    d = {HAIKU: (-0.03, 0.07), SONNET: (-0.05, 0.05), OPUS: (-0.08, 0.02)}
    r = {HAIKU: (0.85, 1.05), SONNET: (0.05, 0.08), OPUS: (0.02, 0.04)}
    assert select_reference(d) == HAIKU
    f_star, out = endpoint_verdict(d, r)
    assert f_star == HAIKU and out != "PASS"
    # The old rule (upper <= +delta) would have picked Sonnet, and Sonnet would PASS.
    assert verdict(d[SONNET], r[SONNET]) == "PASS"


def test_reviewer_scenario_b_e_better_than_all_uses_the_cheapest():
    # E better than all three by 0.02, CI half-width 0.05: nothing is shown worse by > delta.
    d = {m: (-0.03, 0.07) for m in (HAIKU, SONNET, OPUS)}
    r = {HAIKU: (0.90, 1.10), SONNET: (0.05, 0.07), OPUS: (0.02, 0.04)}
    f_star, out = endpoint_verdict(d, r)
    assert f_star == HAIKU
    assert out != "PASS"
    assert verdict(d[OPUS], r[OPUS]) == "PASS"  # what the old fallback to Opus would have said


def test_verdict_three_outcomes():
    assert verdict((-0.04, 0.03), (0.50, 0.75)) == "PASS"
    assert verdict((-0.12, -0.06), (0.50, 0.60)) == "FAIL"
    assert verdict((-0.02, 0.03), (0.76, 0.90)) == "FAIL"
    assert verdict((-0.08, 0.02), (0.50, 0.60)) == "INCONCLUSIVE"
    assert verdict((-0.02, 0.03), (0.60, 0.80)) == "INCONCLUSIVE"
    with pytest.raises(ValueError):
        verdict((0.1, -0.1), (0.5, 0.6))


def test_overall_verdict_code_only_blocks_by_failing():
    assert overall_verdict("PASS", "INCONCLUSIVE") == "PASS"
    assert overall_verdict("PASS", "PASS") == "PASS"
    assert overall_verdict("PASS", "FAIL") == "FAIL"
    assert overall_verdict("INCONCLUSIVE", "PASS") == "INCONCLUSIVE"
    assert overall_verdict("FAIL", "PASS") == "FAIL"


def test_protocol_states_conservative_reference_and_chat_only_savings():
    text = " ".join(PROTOCOL.read_text(encoding="utf-8").split())
    assert "NOT shown worse than E, meaning lower(D_F) <= +delta" in text
    assert "upper bound <= +delta" not in text
    assert "conservative" in text
    assert "savings figure is for chat only" in text
    assert "F* named as its baseline" in text
    assert "Code can only block a pass, by failing" in text
    assert "most likely be INCONCLUSIVE" in text


# ---------------------------------------------------------------- records


def test_valid_answer_record_round_trips():
    rec = CallRecord.from_dict(ok_answer())
    assert isinstance(rec.usage, Usage)
    assert CallRecord.from_dict(rec.to_dict()) == rec
    assert rec.counted_usd == pytest.approx(0.00043)


def test_record_without_billed_usage_is_rejected():
    with pytest.raises(RecordError, match="billed usage"):
        CallRecord.from_dict(ok_answer(usage=None, usage_source=None, cost_usd=None))
    with pytest.raises(RecordError, match="usage_source and cost_usd need billed usage"):
        CallRecord.from_dict(ok_answer(usage=None))


def test_usage_needs_tokens_and_source():
    with pytest.raises(RecordError, match="output_tokens"):
        CallRecord.from_dict(ok_answer(usage={"input_tokens": 3}))
    with pytest.raises(RecordError, match="non-negative"):
        CallRecord.from_dict(ok_answer(usage={"input_tokens": -1, "output_tokens": 2}))
    with pytest.raises(RecordError, match="usage_source"):
        CallRecord.from_dict(ok_answer(usage_source="estimate"))
    with pytest.raises(RecordError, match="cost_usd"):
        CallRecord.from_dict(ok_answer(cost_usd=None))


def test_prices_checked_and_status_required():
    with pytest.raises(RecordError, match="prices_checked"):
        CallRecord.from_dict(ok_answer(prices_checked="soon"))
    with pytest.raises(RecordError, match="status"):
        CallRecord.from_dict(ok_answer(status="done"))
    d = ok_answer()
    del d["prices_checked"]
    with pytest.raises(RecordError, match="prices_checked"):
        CallRecord.from_dict(d)


def test_text_fields_are_refused():
    with pytest.raises(RecordError, match="unknown field"):
        CallRecord.from_dict(ok_answer(prompt="hello"))
    with pytest.raises(RecordError, match="unknown field"):
        CallRecord.from_dict(ok_answer(answer="hi"))
    with pytest.raises(RecordError, match="short code"):
        CallRecord.from_dict(ok_answer(status="error", error_kind="Invalid key sk-ant-123"))


def test_timeout_unconfirmed_is_held_at_worst_case():
    rec = CallRecord.from_dict(
        ok_answer(
            status="timeout_unconfirmed",
            usage=None,
            usage_source=None,
            cost_usd=None,
            answer_sha256=None,
            http_status=None,
            error_kind="timeout",
            attempt=2,
        )
    )
    assert rec.counted_usd == pytest.approx(0.002)
    with pytest.raises(RecordError, match="timeout_unconfirmed"):
        CallRecord.from_dict(ok_answer(status="timeout_unconfirmed"))


def test_error_record():
    rec = CallRecord.from_dict(
        ok_answer(
            status="error",
            usage=None,
            usage_source=None,
            cost_usd=None,
            answer_sha256=None,
            http_status=529,
            error_kind="http_529",
        )
    )
    assert rec.counted_usd == 0.0
    with pytest.raises(RecordError, match="http_status or error_kind"):
        CallRecord.from_dict(
            ok_answer(
                status="error", usage=None, usage_source=None, cost_usd=None, http_status=None
            )
        )


def test_openrouter_records():
    auto = ok_answer(
        provider="openrouter",
        model="openrouter/auto",
        usage_source="openrouter.usage",
        provider_cost_usd=0.0005,
        served_model="x/claude",
    )
    CallRecord.from_dict(auto)
    with pytest.raises(RecordError, match="served_model"):
        CallRecord.from_dict({**auto, "served_model": None})
    with pytest.raises(RecordError, match="provider_cost_usd"):
        CallRecord.from_dict({**auto, "provider_cost_usd": None})
    judge = {
        **auto,
        "role": "judge",
        "model": "google/gemini-4-carbon",
        "served_model": None,
        "answer_sha256": None,
        "target_call_id": "c1",
        "usage": {"input_tokens": 1400, "output_tokens": 200, "reasoning_tokens": 500},
    }
    CallRecord.from_dict(judge)
    with pytest.raises(RecordError, match="target_call_id"):
        CallRecord.from_dict({**judge, "target_call_id": None})


def test_score_records():
    j = ScoreRecord(
        run_id="r",
        item_id="i",
        split="test",
        endpoint="chat",
        model="claude-haiku-5-5",
        grader="judge",
        score=7 / 9,
        raw_score=8,
        judge_call_id="j1",
    )
    assert ScoreRecord.from_dict(j.to_dict()) == j
    with pytest.raises(RecordError, match="raw_score - 1"):
        ScoreRecord(
            run_id="r",
            item_id="i",
            split="test",
            endpoint="chat",
            model="m",
            grader="judge",
            score=0.5,
            raw_score=8,
            judge_call_id="j1",
        )
    u = ScoreRecord(
        run_id="r",
        item_id="i",
        split="test",
        endpoint="chat",
        model="m",
        grader="ungraded",
        score=None,
    )
    assert u.q == 0.0
    t = ScoreRecord(
        run_id="r", item_id="i", split="test", endpoint="code", model="m", grader="tests", score=1
    )
    assert t.q == 1.0
    with pytest.raises(RecordError, match="pass@1"):
        ScoreRecord(
            run_id="r",
            item_id="i",
            split="test",
            endpoint="code",
            model="m",
            grader="tests",
            score=0.5,
        )
