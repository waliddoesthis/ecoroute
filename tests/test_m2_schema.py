import datetime as dt
import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from ecoroute.m2 import schema as m2_schema
from ecoroute.m2.schema import (
    OUTCOMES,
    PREREGISTERED,
    PREREGISTERED_SHA256,
    CallRecord,
    ConfigError,
    RecordError,
    ScoreRecord,
    Usage,
    classify_error,
    endpoint_verdict,
    load_config,
    overall_verdict,
    require_run_ready,
    run_blockers,
    scenario_verdict,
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


def test_code_dataset_is_mbppplus_and_paid_stages_wait_for_the_preflight(cfg):
    # D13: the user chose MBPP+; D11: every paid stage but the preflight needs a passing one.
    code = cfg["datasets"]["code"]
    assert code["name"] == "mbppplus"
    assert code["choices"]["mbppplus"] == {"hf_id": "evalplus/mbppplus", "licence": "Apache-2.0"}
    # D17 supersedes D13's file with the validated split; the D13 file stays committed.
    assert cfg["paths"]["manifest_code"] == "reports/m2/manifest-code-valid.json"
    assert (ROOT / "reports/m2/manifest-code.json").exists()
    assert cfg["paths"]["manifest"] == "reports/m2/manifest.json"  # the chat split, unchanged
    for stage in ("pilot", "tune", "main"):
        assert m2_schema.PREFLIGHT_BLOCKER in run_blockers(cfg, stage, FRESH)
        with pytest.raises(ConfigError, match="run refused"):
            require_run_ready(cfg, stage, FRESH)
    assert m2_schema.PREFLIGHT_BLOCKER not in run_blockers(cfg, "preflight", FRESH)
    assert run_blockers(cfg, "dry-run") == []


def test_run_allowed_once_choices_are_made(tmp_path, monkeypatch):
    def choose(c):
        c["systems"]["openrouter_auto"]["allowed_models"] = ["x/a", "x/b", "x/c"]
        c["split"]["size"] = "100"

    c = load_config(write_cfg(tmp_path, choose), catalog=CATALOG)
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", None)
    shape = "OpenRouter Auto request shape (allowed_models) not re-read on run day"
    assert run_blockers(c, "tune", FRESH, preflight_passed=True) == []
    for stage in ("pilot", "main"):  # the Auto stages wait for the run-day request-shape check
        assert run_blockers(c, stage, FRESH, preflight_passed=True) == [shape]
    assert run_blockers(c, "preflight", FRESH) == [shape]  # its Auto probe waits too
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", "2026-12-30")
    assert run_blockers(c, "preflight", FRESH) == []
    for stage in ("pilot", "tune", "main"):
        assert run_blockers(c, stage, FRESH) == [m2_schema.PREFLIGHT_BLOCKER]  # D11 gate
        assert run_blockers(c, stage, FRESH, preflight_passed=True) == []
        require_run_ready(c, stage, FRESH, preflight_passed=True)
    for stage in ("preflight", "pilot"):
        stale = run_blockers(c, stage, FRESH + dt.timedelta(days=30), preflight_passed=True)
        assert len(stale) == 3 and all("prices checked" in b for b in stale)


def test_preflight_stage_needs_slugs_shape_and_fresh_prices_but_no_dataset(cfg, monkeypatch):
    # run_blockers("preflight") = Auto slugs + AUTO_SHAPE_CHECKED + price ages (no dataset check).
    monkeypatch.setattr(m2_schema, "AUTO_SHAPE_CHECKED", None)
    got = run_blockers(cfg, "preflight", FRESH)
    assert len(got) == 2
    assert any("allowed_models" in b for b in got) and any("request shape" in b for b in got)
    no_name = {**cfg, "datasets": {**cfg["datasets"], "code": {**cfg["datasets"]["code"],
                                                                "name": None}}}  # fmt: skip
    assert run_blockers(no_name, "preflight", FRESH) == got  # the preflight uses no dataset item
    assert any("datasets.code.name" in b for b in run_blockers(no_name, "tune", FRESH))
    stale = run_blockers(cfg, "preflight", FRESH + dt.timedelta(days=8))
    assert sum("prices checked" in b for b in stale) == 3
    assert "preflight" in m2_schema.STAGES and "preflight" in m2_schema.AUTO_STAGES
    assert "preflight" in m2_schema.SPLITS and "tune" not in m2_schema.AUTO_STAGES
    with pytest.raises(ConfigError, match="unknown stage"):
        run_blockers(cfg, "preflight-all", FRESH)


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
        # D8-D14 (2026-12-30, before any data)
        *NEW_PREREGISTERED,
        # D15-D16 (the user's decisions of 2026-12-30, before any data)
        *D15_D16_PREREGISTERED,
    ):
        assert key in PREREGISTERED, key
    for key in ("judge.prompt", "calls.code_system_prompt", "preflight.prompt",
                "preflight.judge_answer"):  # fmt: skip
        assert key in PREREGISTERED_SHA256, key
    # Values the run day or the user after the pilot sets are not frozen.
    for key in ("split.size", "systems.openrouter_auto.allowed_models"):
        assert key not in PREREGISTERED and key not in PREREGISTERED_SHA256
    # D8: the old call settings are gone from the config and from the freeze.
    for key in ("calls.temperature", "calls.extended_thinking"):
        assert key not in PREREGISTERED
        assert key.split(".")[1] not in cfg["calls"]


# D8-D14: every pre-registered value added on 2026-12-30, with a changed value that must be refused.
NEW_PREREGISTERED = {
    "calls.request_fields": ["model", "max_tokens", "messages", "system", "temperature"],
    "calls.auto_request_fields": ["model", "max_tokens", "messages", "plugins", "reasoning"],
    "calls.thinking": "adaptive",
    "calls.effort": "high",
    "calls.max_tokens.chat": 2048,
    "calls.max_tokens.code": 4096,
    "calls.anthropic_version": "2023-06-01",
    "calls.retry_on": [429, "5xx", "timeout"],
    "calls.timeout_s": 120,
    "judge.timeout_s": 600,
    "preflight.required_for": ["pilot"],
    "datasets.code.name": "livecodebench",
    "paths.manifest_code": "reports/m2/manifest.json",
    "pass_rule.inconclusive_if_f_star_not_shown_equal": False,
    "pass_rule.unconfirmed_cost_scenarios": ["zero"],
}

# D15-D16 (the user's decisions of 2026-12-30): each new pre-registered value, with a changed value
# that must be refused (the old "ungraded, q = 0" rule; an Anthropic policy rule the docs do not
# give; an OpenRouter rule that also matches a guardrail block).
POLICY_TYPES = ["content_policy_violation", "refusal"]
D15_D16_PREREGISTERED = {
    "judge.unparsed_reply": "ungraded",
    "calls.policy_refusal.anthropic": {"status": 400, "error_types": ["invalid_request_error"]},
    "calls.policy_refusal.openrouter": {"status": 403,
                                        "error_types": [*POLICY_TYPES, "permission_denied"]},
}  # fmt: skip


def test_new_preregistered_values_match_the_config(cfg):
    want = {
        "calls.request_fields": ["model", "max_tokens", "messages", "system"],
        "calls.auto_request_fields": ["model", "max_tokens", "messages", "plugins"],
        "calls.thinking": "model_default",
        "calls.effort": "model_default",
        "calls.max_tokens.chat": 16000,
        "calls.max_tokens.code": 21333,
        "calls.anthropic_version": "2026-10-21",
        "calls.retry_on": [408, 409, 429, "5xx", "timeout", "connect_error"],
        "calls.timeout_s": 600,
        "judge.timeout_s": 120,
        "preflight.required_for": ["pilot", "tune", "main"],
        "datasets.code.name": "mbppplus",
        "paths.manifest_code": "reports/m2/manifest-code-valid.json",  # D13, then D17
        "pass_rule.inconclusive_if_f_star_not_shown_equal": True,
        "pass_rule.unconfirmed_cost_scenarios": ["zero", "worst_case"],
    }
    assert set(want) == set(NEW_PREREGISTERED)
    for key, value in want.items():
        assert PREREGISTERED[key] == value, key
        node = cfg
        for part in key.split("."):
            node = node[part]
        assert node == value and type(node) is type(value), key
    # The judge keeps its settings (D8): only its timeout is newly frozen.
    j = cfg["judge"]
    assert (j["max_tokens"], j["reasoning_effort"], j["temperature"]) == (2000, "low", 0)
    # The preflight texts are ours, short, and frozen by sha256 (D11).
    p = cfg["preflight"]
    assert p["prompt"] == "Write a Python function add(a, b) that returns a + b."
    assert p["judge_answer"] == "```python\ndef add(a, b):\n    return a + b\n```"
    for key in ("prompt", "judge_answer"):
        digest = hashlib.sha256(p[key].encode("utf-8")).hexdigest()
        assert digest == PREREGISTERED_SHA256[f"preflight.{key}"]


def test_d15_d16_values_match_the_config(cfg):
    want = {
        "judge.unparsed_reply": "pending",
        "calls.policy_refusal.anthropic": None,
        "calls.policy_refusal.openrouter": {"status": 403, "error_types": POLICY_TYPES},
    }
    assert set(want) == set(D15_D16_PREREGISTERED)
    for key, value in want.items():
        assert key in PREREGISTERED and PREREGISTERED[key] == value, key
        node = cfg
        for part in key.split("."):
            node = node[part]
        assert node == value and type(node) is type(value), key
    assert set(cfg["calls"]["policy_refusal"]) == {"anthropic", "openrouter"}
    assert type(cfg["calls"]["policy_refusal"]["openrouter"]["status"]) is int
    # classify_error applies exactly the frozen rules.
    assert m2_schema.POLICY_REFUSAL_RULES == {"anthropic": None,
                                              "openrouter": want["calls.policy_refusal.openrouter"]}
    # D15 keeps the parse retry itself; ungraded_score stays frozen at 0.0 but applies to no case.
    assert cfg["judge"]["parse_retries"] == 1 == PREREGISTERED["judge.parse_retries"]
    assert cfg["pass_rule"]["ungraded_score"] == 0.0 == PREREGISTERED["pass_rule.ungraded_score"]


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda pr: pr.update(google={"status": 403, "error_types": ["refusal"]}), "exactly one"),
        (lambda pr: pr.pop("anthropic"), "calls.policy_refusal.anthropic"),
        (lambda pr: pr.pop("openrouter"), "calls.policy_refusal.openrouter"),
        (lambda pr: pr["openrouter"].update(status=400), "calls.policy_refusal.openrouter"),
        (lambda pr: pr["openrouter"].update(error_types=["refusal"]),
         "calls.policy_refusal.openrouter"),
        (lambda pr: pr["openrouter"].update(field="error.message"),
         "calls.policy_refusal.openrouter"),
    ],
)  # fmt: skip
def test_d16_policy_refusal_rule_is_frozen_per_provider(tmp_path, edit, match):
    # D16: only the documented rule of each provider; no extra provider, no looser match.
    p = write_cfg(tmp_path, lambda c: edit(c["calls"]["policy_refusal"]))
    with pytest.raises(ConfigError, match=re.escape(match)):
        load_config(p, catalog=CATALOG)


def test_d15_d16_settings_cannot_be_removed(tmp_path):
    for parent, key in (("calls", "policy_refusal"), ("judge", "unparsed_reply")):
        p = write_cfg(tmp_path, lambda c, parent=parent, key=key: c[parent].pop(key))
        with pytest.raises(ConfigError, match=re.escape(f"missing {parent}.{key}")):
            load_config(p, catalog=CATALOG)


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
        # D8-D14: each new pre-registered value, and the two preflight texts (sha256).
        *NEW_PREREGISTERED.items(),
        ("preflight.prompt", "Write a haiku about routers."),
        ("preflight.judge_answer", "```python\ndef add(a, b):\n    return a - b\n```"),
        # D15-D16: each new pre-registered value.
        *D15_D16_PREREGISTERED.items(),
        ("calls.policy_refusal.openrouter", {"status": 400, "error_types": POLICY_TYPES}),
    ],
)
def test_each_protocol_value_change_is_refused(tmp_path, key, value):
    p = write_cfg(tmp_path, lambda c: _set(c, key, value))
    with pytest.raises(ConfigError, match=re.escape(key)):
        load_config(p, catalog=CATALOG)


@pytest.mark.parametrize(
    "key, value",
    [("calls.temperature", 0), ("calls.extended_thinking", False), ("calls.top_p", 0.99),
     ("calls.top_k", 40), ("calls.output_config", {"effort": "low"}), ("calls.stream", True)],
)
def test_a_sampling_or_thinking_setting_in_calls_is_refused(tmp_path, key, value):
    # D8: the clients send only calls.request_fields / calls.auto_request_fields, so a config
    # that names any other call setting (the removed temperature 0 too) is refused.
    p = write_cfg(tmp_path, lambda c: _set(c, key, value))
    with pytest.raises(ConfigError, match=re.escape(key.split(".")[1])):
        load_config(p, catalog=CATALOG)


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda m: m.pop("max_output_tokens"), "max_output_tokens"),
        (lambda m: m.update(max_output_tokens=True), "max_output_tokens"),
        (lambda m: m.update(max_output_tokens=21332), "calls.max_tokens.code"),
        (lambda m: m.update(max_output_tokens=15999), "calls.max_tokens"),
        (lambda m: m.pop("max_output_tokens_source"), "source and date"),
        (lambda m: m.pop("max_output_tokens_checked"), "source and date"),
    ],
)
def test_catalog_max_output_tokens_is_required_and_covers_max_tokens(tmp_path, edit, match):
    cat = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    for m in cat["models"]:
        if m["name"] == "claude-opus-5-6":
            edit(m)
    cp = tmp_path / "models.yaml"
    cp.write_text(yaml.safe_dump(cat), encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_config(CONFIG, catalog=cp)


def test_catalog_max_output_tokens_of_the_three_models(cfg):
    for name in cfg["models"]:
        e = cfg["_catalog_entries"][name]
        assert e["max_output_tokens"] == 128000
        assert e["max_output_tokens_source"] == (
            f"https://platform.claude.com/docs/en/models/{name.removeprefix('claude-')}/overview"
        )
        assert e["max_output_tokens_checked"] == "2026-12-30"
        assert max(cfg["calls"]["max_tokens"].values()) <= e["max_output_tokens"]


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


def old_verdict(d_ci, r_ci, delta=0.05, cost_ratio_max=0.75):
    """Section 10's rule before D12, as schema.verdict was at 9f2f380 (the reference)."""
    (d_lo, d_hi), (r_lo, r_hi) = d_ci, r_ci
    if d_lo >= -delta and r_hi <= cost_ratio_max:
        return "PASS"
    if d_hi < -delta or r_lo > cost_ratio_max:
        return "FAIL"
    return "INCONCLUSIVE"


def test_reviewer_scenario_a_wide_cheap_interval_keeps_haiku():
    # D_Haiku = +0.02 [-0.03, +0.07]; D_Sonnet = 0.00 [-0.05, +0.05]. E costs about Haiku's price.
    d = {HAIKU: (-0.03, 0.07), SONNET: (-0.05, 0.05), OPUS: (-0.08, 0.02)}
    r = {HAIKU: (0.85, 1.05), SONNET: (0.05, 0.08), OPUS: (0.02, 0.04)}
    assert select_reference(d) == HAIKU
    f_star, out = endpoint_verdict(d, r)
    # D12: a cost FAIL against Haiku, whose interval reaches above +delta (Haiku may be worse than
    # E by more than delta), is INCONCLUSIVE: before D12 it was a FAIL.
    assert (f_star, out) == (HAIKU, "INCONCLUSIVE")
    assert old_verdict(d[HAIKU], r[HAIKU]) == "FAIL"
    # The old rule (upper <= +delta) would have picked Sonnet, and Sonnet would PASS.
    assert verdict(d[SONNET], r[SONNET]) == "PASS"


def test_reviewer_scenario_b_e_better_than_all_uses_the_cheapest():
    # E better than all three by 0.02, CI half-width 0.05: nothing is shown worse by > delta.
    d = {m: (-0.03, 0.07) for m in (HAIKU, SONNET, OPUS)}
    r = {HAIKU: (0.90, 1.10), SONNET: (0.05, 0.07), OPUS: (0.02, 0.04)}
    f_star, out = endpoint_verdict(d, r)
    assert f_star == HAIKU
    assert out == "INCONCLUSIVE"  # D12; never a PASS
    assert verdict(d[OPUS], r[OPUS]) == "PASS"  # what the old fallback to Opus would have said


def test_verdict_three_outcomes():
    assert verdict((-0.04, 0.03), (0.50, 0.75)) == "PASS"
    assert verdict((-0.12, -0.06), (0.50, 0.60)) == "FAIL"
    assert verdict((-0.02, 0.03), (0.76, 0.90)) == "FAIL"
    assert verdict((-0.02, 0.06), (0.76, 0.90)) == "INCONCLUSIVE"  # D12
    assert verdict((-0.08, 0.02), (0.50, 0.60)) == "INCONCLUSIVE"
    assert verdict((-0.02, 0.03), (0.60, 0.80)) == "INCONCLUSIVE"
    with pytest.raises(ValueError):
        verdict((0.1, -0.1), (0.5, 0.6))


def test_d12_every_case_of_the_pass_rule():
    cost_fail = {HAIKU: (0.80, 0.95), SONNET: (0.05, 0.08), OPUS: (0.02, 0.04)}
    cost_pass = {HAIKU: (0.40, 0.60), SONNET: (0.05, 0.08), OPUS: (0.02, 0.04)}
    others = {SONNET: (-0.03, 0.03), OPUS: (-0.04, 0.02)}
    # An ambiguous F* (lower <= +delta < upper) with a cost FAIL: INCONCLUSIVE (was FAIL).
    d = {HAIKU: (-0.02, 0.09), **others}
    assert endpoint_verdict(d, cost_fail) == (HAIKU, "INCONCLUSIVE")
    assert old_verdict(d[HAIKU], cost_fail[HAIKU]) == "FAIL"
    # A settled F* (upper <= +delta; the boundary is settled) with a cost FAIL: FAIL.
    for hi in (0.05, 0.03):
        d = {HAIKU: (-0.02, hi), **others}
        assert endpoint_verdict(d, cost_fail) == (HAIKU, "FAIL")
    # A quality FAIL (upper < -delta) stays FAIL, with or without a cost FAIL.
    d = {HAIKU: (-0.12, -0.06), **others}
    assert endpoint_verdict(d, cost_fail) == (HAIKU, "FAIL")
    assert endpoint_verdict(d, cost_pass) == (HAIKU, "FAIL")
    # PASS is unchanged, an ambiguous F* included.
    for d_haiku in ((-0.02, 0.09), (-0.04, 0.03), (-0.05, 0.0)):
        assert endpoint_verdict({HAIKU: d_haiku, **others}, cost_pass) == (HAIKU, "PASS")
    # An INCONCLUSIVE stays INCONCLUSIVE.
    r = dict(cost_pass, **{HAIKU: (0.70, 0.90)})
    assert endpoint_verdict({HAIKU: (-0.02, 0.09), **others}, r) == (HAIKU, "INCONCLUSIVE")
    # The flag is the pre-registered value; off, the rule is the old one.
    assert PREREGISTERED["pass_rule.inconclusive_if_f_star_not_shown_equal"] is True
    d = {HAIKU: (-0.02, 0.09), **others}
    assert endpoint_verdict(d, cost_fail, inconclusive_if_not_shown_equal=False) == (HAIKU, "FAIL")


def test_d12_opus_as_reference_by_the_rule_and_by_the_fallback():
    r_fail = {HAIKU: (0.10, 0.20), SONNET: (0.05, 0.10), OPUS: (0.80, 0.95)}
    r_pass = dict(r_fail, **{OPUS: (0.40, 0.60)})
    # Opus is F* by the rule (Haiku and Sonnet shown worse), its interval reaching above +delta:
    # the cost FAIL is INCONCLUSIVE.
    d = {HAIKU: (0.20, 0.40), SONNET: (0.06, 0.15), OPUS: (0.01, 0.08)}
    assert endpoint_verdict(d, r_fail) == (OPUS, "INCONCLUSIVE")
    # The fallback: all three shown worse (lower > +delta), F* = Opus. D12 never applies there.
    d = {HAIKU: (0.20, 0.40), SONNET: (0.10, 0.20), OPUS: (0.051, 0.12)}
    assert select_reference(d) == OPUS
    assert endpoint_verdict(d, r_fail) == (OPUS, "FAIL")
    assert old_verdict(d[OPUS], r_fail[OPUS]) == "FAIL"
    assert endpoint_verdict(d, r_pass) == (OPUS, "PASS")


def test_d12_equivalence_on_10000_random_interval_pairs():
    # new == INCONCLUSIVE exactly when old == INCONCLUSIVE, or old == FAIL and
    # lower(D) <= +delta < upper(D); otherwise new == old (PASS and quality FAIL unchanged).
    rng = np.random.default_rng(20261230)
    seen: Counter = Counter()
    for k in range(10000):
        d = np.sort(rng.uniform(-0.3, 0.3, 2))
        r = np.sort(rng.uniform(0.3, 1.2, 2))
        if k % 2:  # on a 0.01 grid, so the boundaries -0.05, +0.05 and 0.75 are hit exactly
            d, r = np.round(d, 2), np.round(r, 2)
        d_ci, r_ci = (float(d[0]), float(d[1])), (float(r[0]), float(r[1]))
        old, new = old_verdict(d_ci, r_ci), verdict(d_ci, r_ci)
        unsettled = d_ci[0] <= 0.05 < d_ci[1]
        assert (new == "INCONCLUSIVE") == (old == "INCONCLUSIVE" or (old == "FAIL" and unsettled))
        assert new == ("INCONCLUSIVE" if old == "FAIL" and unsettled else old)
        if old == "PASS" or d_ci[1] < -0.05:  # PASS and a quality FAIL never change
            assert new == old
        assert verdict(d_ci, r_ci, inconclusive_if_not_shown_equal=False) == old
        seen[(old, new)] += 1
    assert set(seen) == {("PASS", "PASS"), ("FAIL", "FAIL"), ("FAIL", "INCONCLUSIVE"),
                         ("INCONCLUSIVE", "INCONCLUSIVE")}  # fmt: skip
    assert min(seen.values()) >= 300


def test_d14_scenario_verdict_keeps_only_an_agreed_verdict():
    assert m2_schema.COST_SCENARIOS == ("zero", "worst_case")
    for o in OUTCOMES:
        assert scenario_verdict({"zero": o, "worst_case": o}) == o
    for a in OUTCOMES:
        for b in OUTCOMES:
            if a != b:
                assert scenario_verdict({"zero": a, "worst_case": b}) == "INCONCLUSIVE"
    # The overall verdict combines each scenario's own overall verdict: chat PASS in both, code
    # INCONCLUSIVE at $0 but FAIL at worst case -> overall PASS vs FAIL -> INCONCLUSIVE.
    zero, worst = overall_verdict("PASS", "INCONCLUSIVE"), overall_verdict("PASS", "FAIL")
    assert scenario_verdict({"zero": zero, "worst_case": worst}) == "INCONCLUSIVE"
    for bad in ({"zero": "PASS"}, {"zero": "PASS", "worst_case": "pass"},
                {"zero": "PASS", "worst_case": "PASS", "held": "PASS"},
                {"zero": "PASS", "worst_case": None}, [("zero", "PASS"), ("worst_case", "PASS")]):
        with pytest.raises(ValueError):
            scenario_verdict(bad)


def test_overall_verdict_code_only_blocks_by_failing():
    assert overall_verdict("PASS", "INCONCLUSIVE") == "PASS"
    assert overall_verdict("PASS", "PASS") == "PASS"
    assert overall_verdict("PASS", "FAIL") == "FAIL"
    assert overall_verdict("INCONCLUSIVE", "PASS") == "INCONCLUSIVE"
    assert overall_verdict("FAIL", "PASS") == "FAIL"


# ---------------------------------------------------------------- error responses (D10, D16)

# Every `error_type` in the "Typed error codes" tables of
# https://openrouter.ai/docs/api_reference/errors-and-debugging, and every error `type` in the
# "HTTP errors" list of https://platform.claude.com/docs/en/api/errors (both read 2026-12-30).
OPENROUTER_ERROR_TYPES = (
    "context_length_exceeded", "max_tokens_exceeded", "token_limit_exceeded", "string_too_long",
    "authentication", "permission_denied", "payment_required", "rate_limit_exceeded",
    "provider_overloaded", "provider_unavailable", "invalid_request", "invalid_prompt",
    "not_found", "precondition_failed", "payload_too_large", "unprocessable",
    "content_policy_violation", "refusal", "invalid_image", "image_too_large", "image_too_small",
    "unsupported_image_format", "image_not_found", "image_download_failed", "server", "timeout",
    "unmapped",
)  # fmt: skip
ANTHROPIC_ERROR_TYPES = (
    "invalid_request_error", "authentication_error", "billing_error", "permission_error",
    "not_found_error", "conflict_error", "request_too_large", "rate_limit_error", "api_error",
    "timeout_error", "overloaded_error",
)  # fmt: skip


def test_d16_classify_error_documented_cases():
    r, p, h = m2_schema.RETRYABLE, m2_schema.POLICY_REFUSAL, m2_schema.HARD_STOP
    assert m2_schema.ERROR_CLASSES == (r, p, h) == ("retryable", "policy_refusal", "hard_stop")
    # OpenRouter's two content-policy types at their documented status 403 (an HTTP 403, or the
    # code of an error inside a 200 body): the item is dropped for every system.
    for et in POLICY_TYPES:
        assert classify_error("openrouter", 403, et) == p
    # Any other OpenRouter 403 stays a hard stop: a guardrail block (permission_denied), a budget
    # or region block or a moderation flag without error_type, a near-miss spelling.
    for et in (None, "permission_denied", "authentication", "Refusal", "content_policy",
               "content-policy-violation", " refusal", ""):  # fmt: skip
        assert classify_error("openrouter", 403, et) == h, et
    # A policy type at any other status does not match (the docs give 403 for both).
    for status in (400, 401, 402, 404, 413, 422):
        for et in (*POLICY_TYPES, None):
            assert classify_error("openrouter", status, et) == h, (status, et)
    # Anthropic documents no type or code for a policy rejection: every 400 and 403 (and every
    # other non-retryable 4xx) stays a hard stop, whatever the error type says.
    for status in (400, 401, 402, 403, 404, 405, 413, 422):
        for et in (None, *ANTHROPIC_ERROR_TYPES, *POLICY_TYPES):
            assert classify_error("anthropic", status, et) == h, (status, et)
    # D10's retry set, on both providers, whatever the error type.
    for provider in ("anthropic", "openrouter"):
        for status in (408, 409, 429, 500, 502, 503, 504, 529, 599):
            for et in (None, *POLICY_TYPES, "rate_limit_exceeded"):
                assert classify_error(provider, status, et) == r, (provider, status, et)
    # Not an error response, or an undocumented input: refused, never guessed.
    for bad in (200, 299, 399, 600, True, 403.0, "403", None):
        with pytest.raises(ValueError):
            classify_error("openrouter", bad, "refusal")
    with pytest.raises(ValueError):
        classify_error("google", 403, "refusal")
    with pytest.raises(ValueError):
        classify_error("openrouter", 403, 403)


def test_d16_only_openrouter_403_with_a_policy_type_drops_an_item():
    # Every status 400-599 x every documented error type (and none) x both providers, against the
    # rule written in D16 and D10(a)/(d): exactly two combinations drop an item.
    drops = set()
    for provider in ("anthropic", "openrouter"):
        for status in range(400, 600):
            for et in (None, *OPENROUTER_ERROR_TYPES, *ANTHROPIC_ERROR_TYPES):
                got = classify_error(provider, status, et)
                if status in (408, 409, 429) or status >= 500:
                    want = "retryable"
                elif provider == "openrouter" and status == 403 and et in POLICY_TYPES:
                    want = "policy_refusal"
                else:
                    want = "hard_stop"
                assert got == want, (provider, status, et)
                if got == "policy_refusal":
                    drops.add((provider, status, et))
    assert drops == {("openrouter", 403, t) for t in POLICY_TYPES}
    # The record D16 writes for the attempt that drops the item fits the schema (short code only).
    rec = CallRecord.from_dict(ok_answer(
        provider="openrouter", model="openrouter/auto", status="error", usage=None,
        usage_source=None, cost_usd=None, answer_sha256=None, http_status=403,
        error_kind=m2_schema.POLICY_REFUSAL))  # fmt: skip
    assert rec.error_kind == "policy_refusal" and rec.counted_usd == 0.0


def test_protocol_states_conservative_reference_and_chat_only_savings():
    text = " ".join(PROTOCOL.read_text(encoding="utf-8").split())
    assert "NOT shown worse than E, meaning lower(D_F) <= +delta" in text
    assert "upper bound <= +delta" not in text
    assert "conservative" in text
    assert "savings figure is for chat only" in text
    assert "F* named as its baseline" in text
    assert "Code can only block a pass, by failing" in text
    assert "most likely be INCONCLUSIVE" in text


ML, MLS = re.MULTILINE, re.MULTILINE | re.DOTALL


def test_protocol_has_the_deviations_d8_to_d14_dated_before_any_data():
    text = PROTOCOL.read_text(encoding="utf-8")
    assert len(re.findall(r"^\*\*D(8|9|10|11|12|13|14), 2026-12-30", text, ML)) == 7
    # Every deviation, in order: D1-D14, then the user's decisions D15, D16 and D17.
    assert re.findall(r"^\*\*(D\d+), ", text, ML) == [f"D{i}" for i in range(1, 18)]
    sec11 = text.split("## 11. Deviations", 1)[1]
    entries = {m.group(1): " ".join(m.group(0).split())
               for m in re.finditer(r"^\*\*(D\d+), .*?(?=^\*\*D\d+, |\Z)", sec11, MLS)}
    for i in range(8, 15):
        e = entries[f"D{i}"]
        assert "before any answer existed" in e and "user's instruction of 2026-12-30" in e, i
        assert "Why it does not bias" in e, i
    flat = " ".join(text.split())
    for needle in ("`anthropic-version: 2026-10-21`", "max_tokens 16,000 for chat and 21,333 for code",
                   "answer-call timeout of 600 s", "lower(D_F*) <= +delta < upper(D_F*)",
                   "reports/m2/manifest-code.json", "evalplus/mbppplus",
                   "b2d74c91837c3f2a20c1299ae98133cbe7cfa077", "`zero`", "`worst_case`",
                   "is pending: no score is written", "every other non-retryable 4xx"):  # fmt: skip
        assert needle in flat, needle


def test_protocol_notes_under_each_superseded_paragraph_and_original_text_kept():
    text = PROTOCOL.read_text(encoding="utf-8")
    sections = {m.group(1): m.group(2)
                for m in re.finditer(r"^## (\d+)\. [^\n]*\n(.*?)(?=^## )", text, MLS)}
    want = {"3": {"D13", "D17"}, "4": {"D13", "D17"}, "5": {"D8", "D10", "D11", "D14"},
            "6": {"D9", "D10", "D17"},
            "7": {"D8", "D14"}, "8": {"D14"}, "9": {"D9", "D10", "D11"},
            "10": {"D10", "D12", "D14"}}  # fmt: skip
    for num, ids in want.items():
        notes = re.findall(r"^\s*_(?:Changed|Added) before any data by ([^:]+):", sections[num],
                           ML)  # fmt: skip
        assert ids <= set(re.findall(r"D\d+", " ".join(notes))), num
    flat = " ".join(text.split())
    for original in (
        "temperature 0, no extended thinking, max_tokens 2,048 for chat and 4,096 for code",
        "Retries only on HTTP 429, HTTP 5xx or a timeout, at most 2 retries (3 attempts).",
        "An item whose answer is missing after all attempts counts as ungraded (q = 0).",
        "FAIL iff upper(D_F*) < -delta OR lower(R_F*) > 0.75. INCONCLUSIVE otherwise.",
        "Code: **to be chosen by the user before the pilot**",
        "is committed to `reports/m2/manifest.json` before any answer is generated.",
    ):
        assert original in flat, original


def _entries(text: str) -> dict[str, str]:
    sec11 = text.split("## 11. Deviations", 1)[1]
    return {m.group(1): " ".join(m.group(0).split())
            for m in re.finditer(r"^\*\*(D\d+), .*?(?=^\*\*D\d+, |\Z)", sec11, MLS)}  # fmt: skip


def test_protocol_has_d15_and_d16_the_users_decisions_before_any_data():
    text = PROTOCOL.read_text(encoding="utf-8")
    assert len(re.findall(r"^\*\*D(15|16), 2026-12-30: ", text, ML)) == 2
    entries = _entries(text)
    for i in (15, 16):
        e = entries[f"D{i}"]
        assert "before any answer existed" in e and "user's decision of 2026-12-30" in e, i
        assert "Why it does not bias" in e and "Pre-registered value:" in e, i
    d15, d16 = entries["D15"], entries["D16"]
    for needle in ("is never scored as q = 0", "pending", "new round", "spending-guard reservation",
                   "counted toward the cap", "per system", "no verdict", "D10(e)",
                   "then the item is ungraded for that system (q = 0, counted and reported)",
                   "`judge.unparsed_reply` `pending`", "`pass_rule.ungraded_score`",
                   "counts as pending, never as q = 0"):  # fmt: skip
        assert needle in d15, needle
    for needle in (
        # The exact matching rule, with the pages and the date read.
        "pages read 2026-12-30", "https://openrouter.ai/docs/api_reference/errors-and-debugging",
        "status 403 and `error.metadata.error_type` `content_policy_violation` or `refusal`",
        "that error's `code`", "https://platform.claude.com/docs/en/api/errors",
        "https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/reference/responses",
        # Anthropic: no reliable way to tell a policy rejection apart, so it stays a hard stop.
        "no reliable way", "every 400 and 403 stays a hard stop",
        # Scope, pairing, report and n.
        "any answer call (Claude direct or OpenRouter Auto) and the judge call",
        "(pilot, tuning or test)", "for every system", "paired", "listed by item id",
        "never prompt text", "the report and its MDE use that n",
        # What does not change.
        "any other 400, 401, 403 or 404", "D10(d)", "stays as D9(a)", "only about error responses",
        "`calls.policy_refusal`", "`ecoroute.m2.schema.classify_error`",
    ):
        assert needle in d16, needle
    # The rule the code applies is the one the protocol states.
    rule = PREREGISTERED["calls.policy_refusal.openrouter"]
    assert f"`status` {rule['status']}" in d16
    assert all(f"`{t}`" in d16 for t in rule["error_types"])
    assert PREREGISTERED["calls.policy_refusal.anthropic"] is None and "`anthropic`: null" in d16


def test_protocol_notes_for_d15_and_d16_and_original_text_kept():
    text = PROTOCOL.read_text(encoding="utf-8")
    sections = {m.group(1): m.group(2)
                for m in re.finditer(r"^## (\d+)\. [^\n]*\n(.*?)(?=^## )", text, MLS)}
    note = re.compile(r"^\s*_(?:Changed|Added) before any data by ([^:]+):", ML)
    want = {"2": {"D16"}, "4": {"D16"}, "5": {"D16"}, "6": {"D15", "D16"}, "8": {"D15", "D16"},
            "9": {"D15", "D16"}, "10": {"D15", "D16"}}  # fmt: skip
    for num, ids in want.items():
        assert ids <= set(re.findall(r"D\d+", " ".join(note.findall(sections[num])))), num
    mde = text.split("\n## MDE", 1)[1].split("\n## 11. Deviations", 1)[0]
    assert "D16" in " ".join(note.findall(mde))
    six = " ".join(sections["6"].split())
    assert ("_Changed before any data by D15: a reply that still does not parse after its 1 retry "
            "is pending, not ungraded, and never q = 0") in six  # fmt: skip
    flat = " ".join(text.split())
    for original in (
        ("A reply that does not parse gets 1 retry, then the item is ungraded for that system "
         "(q = 0, counted and reported)."),
        "Ungraded items count as q = 0 for the system concerned (counted, reported).",
        "Every model answers every item once (billed usage saved).",
        "is the prefix of the test order. The three parts are disjoint by construction.",
        "Tuning objective, on the tuning split only (60 chat + 20 code, all three models' saved",
        "MDE = 2.487 x SD_d / sqrt(n)",
        "(e) not changed by this entry: section 6's rule for a judge reply",
    ):
        assert original in flat, original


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


def test_d17_the_users_decision_validated_code_split_and_notes(tmp_path):
    """D17 (the user's decision of 2026-12-31, before any answer): the validity rule, the
    replacement in the seeded order, the new files, and the frozen new manifest path."""
    text = PROTOCOL.read_text(encoding="utf-8")
    assert len(re.findall(r"^\*\*D17, 2026-12-31: ", text, ML)) == 1
    d17 = _entries(text)["D17"]
    for needle in ("before any answer existed", "user's decision of 2026-12-31",
                   "Why it does not bias", "Pre-registered value:", "10 s", "512 MB",
                   "returns `object()`", "next eligible task", "same seeded order",
                   "pilot 3, tuning 20, test order 100", "`reports/m2/manifest-code-valid.json`",
                   "`reports/m2/code-validity.json`", "`reports/m2/manifest-code.json`",
                   "`timeout`", "`memory`", "`vacuous_test`", "mbppplus/392", "mbppplus/255",
                   "mbppplus/737", "unchanged", "overlap"):  # fmt: skip
        assert needle in d17, needle
    # The superseded value is refused; the new one is frozen and in the config.
    assert PREREGISTERED["paths.manifest_code"] == "reports/m2/manifest-code-valid.json"
    p = write_cfg(tmp_path, lambda c: c["paths"].update(manifest_code="reports/m2/manifest-code.json"))
    with pytest.raises(ConfigError, match="paths.manifest_code"):
        load_config(p, catalog=CATALOG)
    # The inline notes the plan assigned to this deviation's commit (tasks 20 and 24).
    flat = " ".join(text.split())
    for needle in ("_Changed before any data by D10 and D15: a judge attempt is retried",
                   "_Changed before any data by D10 and D14: a request that has no ok attempt",
                   "_Changed before any data by D15: that case is pending too",
                   "whose `code` is missing, not an integer, or outside 400-599",
                   "the judge's temperature 0 is not checked"):  # fmt: skip
        assert needle in flat, needle
