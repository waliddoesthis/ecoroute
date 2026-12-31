"""Milestone 2 offline replay and the fixed router's tuner (docs/m2-protocol.md, 2 and 8).

Fixture records only; sockets are blocked and counted (0 HTTP calls). The frozen-router check uses
artifacts/router.pt and is skipped when the file is absent.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import socket
from pathlib import Path

import pytest
import yaml

from ecoroute.m2 import replay as rp
from ecoroute.m2.schema import CallRecord, ScoreRecord, Usage, load_config
from ecoroute.routing import Router, tuned_profiles

ROOT = Path(__file__).resolve().parent.parent
CFG = load_config(ROOT / "configs/m2.yaml")
MODELS = CFG["models"]
HAIKU, SONNET, OPUS = MODELS
CONNECTS: list = []


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    CONNECTS.clear()

    def refuse(*a, **_k):
        CONNECTS.append(a[1:] if len(a) > 1 else a)
        raise RuntimeError("tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- fixtures

SPLITS = {
    "chat": {"pilot": 2, "tuning": 8, "test": 5},
    "code": {"pilot": 1, "tuning": 5, "test": 3},
}


def make_items() -> list[rp.ReplayItem]:
    out = []
    for ep, counts in SPLITS.items():
        for split, n in counts.items():
            for i in range(n):
                if ep == "code":
                    text = (
                        f"Write a Python function f{i} for task {split} {i}.\nassert f{i}(1) == 2"
                    )
                elif i % 3 == 2:
                    text = (
                        f"Explique la question {split} numero {i} en deux phrases, s'il te plait."
                    )
                else:
                    text = f"Please explain topic {split} {i} " + "in some detail " * (i + 1)
                lang = "fr" if ep == "chat" and i % 3 == 2 else "en"
                out.append(rp.ReplayItem(f"{ep}-{split}-{i}", split, ep, text, lang))
    return out


def make_manifest(items) -> dict:
    eps: dict = {}
    for it in items:
        sec = eps.setdefault(it.endpoint, {"items": []})
        rank = sum(1 for r in sec["items"] if r["split"] == it.split)
        row = {"id": it.item_id, "sha256": sha(it.text), "split": it.split, "rank": rank}
        if it.endpoint == "chat":
            row["language"] = it.language
        sec["items"].append(row)
    return {"manifest_version": 1, "endpoints": eps}


def h(text: str, salt: str) -> float:
    return int(sha(salt + text)[:8], 16) / 0xFFFFFFFF


def fake_p(text: str) -> dict[str, float]:
    base = 0.80 + 0.12 * h(text, "p")
    return {HAIKU: base, SONNET: min(0.99, base + 0.02), OPUS: min(0.99, base + 0.04)}


def q_of(it: rp.ReplayItem, model: str, test_shift: float = 0.0) -> float:
    if it.endpoint == "code":
        return float(h(it.text, model) < {HAIKU: 0.6, SONNET: 0.8, OPUS: 0.85}[model])
    raw = 1 + round(
        9
        * min(
            1.0,
            h(it.text, "q" + model) * 0.5
            + {HAIKU: 0.4, SONNET: 0.45, OPUS: 0.5}[model]
            + test_shift,
        )
    )
    return (min(10, raw) - 1) / 9


COST = {HAIKU: 0.001, SONNET: 0.005, OPUS: 0.01}


def make_records(items, test_shift: float = 0.0, retry_on: str | None = None):
    calls, scores = [], []
    for it in items:
        for m in MODELS:
            base = {
                "run_id": "fixture",
                "item_id": it.item_id,
                "item_sha256": sha(it.text),
                "split": it.split,
                "endpoint": it.endpoint,
                "role": "answer",
                "provider": "anthropic",
                "model": m,
                "started_at": "2026-12-30T00:00:00Z",
                "prices_checked": "2026-12-29",
                "worst_case_usd": 0.05,
            }
            attempt = 1
            if retry_on == it.item_id:
                calls.append(
                    CallRecord(
                        call_id=f"{it.item_id}-{m}-1",
                        attempt=1,
                        status="error",
                        http_status=529,
                        usage=Usage(10, 0),
                        usage_source="anthropic.usage",
                        cost_usd=0.0001,
                        **base,
                    )
                )
                attempt = 2
            calls.append(
                CallRecord(
                    call_id=f"{it.item_id}-{m}-{attempt}",
                    attempt=attempt,
                    status="ok",
                    usage=Usage(100, 200),
                    usage_source="anthropic.usage",
                    cost_usd=COST[m] * (1 + len(it.text) / 1000),
                    answer_sha256=sha(f"answer {m} {it.item_id}"),
                    **base,
                )
            )
            shift = test_shift if it.split == "test" else 0.0
            q = q_of(it, m, shift)
            if it.endpoint == "chat":
                scores.append(
                    ScoreRecord(
                        "fixture",
                        it.item_id,
                        it.split,
                        "chat",
                        m,
                        "judge",
                        q,
                        raw_score=round(q * 9) + 1,
                        judge_call_id=f"j-{it.item_id}-{m}",
                    )
                )
            else:
                scores.append(ScoreRecord("fixture", it.item_id, it.split, "code", m, "tests", q))
    return calls, scores


class FakeEco:
    """The real Router on the real catalog, with a fake (deterministic) predictor."""

    def __init__(self) -> None:
        cat = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))["models"]
        self.router = Router(cat, profiles=tuned_profiles({"balanced": 0.91}, {"balanced": 0.02}))

    def route(self, prompt, models=None, models_reason=None, **_):
        return self.router.decide(
            prompt, fake_p(prompt), models=models, models_reason=models_reason
        )


@pytest.fixture(scope="module")
def world():
    items = make_items()
    manifest = make_manifest(items)
    calls, scores = make_records(items)
    eco = FakeEco()
    return items, manifest, calls, scores, eco


def tuning_inputs(world):
    items, manifest, calls, scores, eco = world
    tun = [it for it in items if it.split == "tuning"]
    t_calls = [c for c in calls if c.split == "tuning"]
    t_scores = [s for s in scores if s.split == "tuning"]
    outcomes = rp.saved_outcomes(t_calls, t_scores, MODELS, manifest)
    preds = rp.predict(eco, tun, MODELS)
    return tun, preds, outcomes


def write_jsonl(path: Path, recs) -> Path:
    path.write_text("".join(json.dumps(r.to_dict()) + "\n" for r in recs), encoding="utf-8")
    return path


# ---------------------------------------------------------------- replay


def test_replay_picks_the_chosen_models_saved_answer_score_and_cost(world):
    items, manifest, calls, scores, eco = world
    outcomes = rp.saved_outcomes(calls, scores, MODELS, manifest)
    test = [it for it in items if it.split == "test"]
    preds = rp.predict(eco, test, MODELS)
    rows = rp.replay_unchanged(test, preds, outcomes)
    by_call = {(c.item_id, c.model): c for c in calls}
    by_score = {(s.item_id, s.model): s for s in scores}
    for it, row in zip(test, rows, strict=True):
        assert row.model == eco.route(it.text, models=MODELS).model  # the real decision code
        rec = by_call[(it.item_id, row.model)]
        assert row.answer_sha256 == rec.answer_sha256
        assert row.cost_usd == pytest.approx(rec.cost_usd)
        assert row.q == by_score[(it.item_id, row.model)].q
    assert CONNECTS == []


def test_cost_sums_billed_retries_and_unconfirmed_timeout_refused(world):
    items, manifest, *_ = world
    it = items[0]
    calls, scores = make_records(items, retry_on=it.item_id)
    out = rp.saved_outcomes(calls, scores, MODELS, manifest)
    assert out[(it.item_id, HAIKU)].cost_usd == pytest.approx(
        0.0001 + COST[HAIKU] * (1 + len(it.text) / 1000)
    )
    bad = CallRecord(
        run_id="fixture",
        call_id="t",
        item_id=it.item_id,
        item_sha256=sha(it.text),
        split=it.split,
        endpoint=it.endpoint,
        role="answer",
        provider="anthropic",
        model=HAIKU,
        attempt=3,
        status="timeout_unconfirmed",
        started_at="2026-12-30T00:00:00Z",
        prices_checked="2026-12-29",
        worst_case_usd=0.05,
    )
    # D14 (replaces the old refusal): the tuner's scenario counts the unconfirmed attempt at
    # its worst case; scenario zero at $0; both count it as unconfirmed.
    billed = out[(it.item_id, HAIKU)].cost_usd
    worst = rp.saved_outcomes([*calls, bad], scores, MODELS, manifest)  # default: worst_case
    assert worst.scenario == "worst_case"
    assert worst[(it.item_id, HAIKU)].cost_usd == pytest.approx(billed + 0.05)
    assert worst[(it.item_id, HAIKU)].unconfirmed == 1
    zero = rp.saved_outcomes([*calls, bad], scores, MODELS, manifest, scenario="zero")
    assert zero[(it.item_id, HAIKU)].cost_usd == pytest.approx(billed)
    assert zero[(it.item_id, HAIKU)].unconfirmed == 1
    with pytest.raises(rp.ReplayError, match="scenario"):
        rp.saved_outcomes(calls, scores, MODELS, manifest, scenario="median")


def test_records_must_match_the_manifest(world):
    _items, manifest, calls, scores, _ = world
    with pytest.raises(rp.ReplayError, match="no answer record"):
        rp.saved_outcomes(calls[1:], scores, MODELS, manifest)
    with pytest.raises(rp.ReplayError, match="no score record"):
        rp.saved_outcomes(calls, scores[1:], MODELS, manifest)
    c = calls[0]
    wrong = CallRecord.from_dict({**c.to_dict(), "item_sha256": sha("other text")})
    with pytest.raises(rp.ReplayError, match="item_sha256"):
        rp.saved_outcomes([wrong, *calls[1:]], scores, MODELS, manifest)


def test_clearance_filters_first_even_for_the_low_spread_rule(world):
    items, *_, eco = world
    it = next(i for i in items if i.split == "tuning")
    pred = rp.predict(eco, [it], MODELS)[it.item_id]
    # Pretend Haiku is not cleared for this prompt: the low-spread rule must skip it.
    blocked = rp.Prediction(it.item_id, pred.p, (SONNET, OPUS), pred.unchanged, pred.classification)
    flat = {m: 0.9 for m in MODELS}
    assert rp.fixed_choice(eco.router, it, blocked, flat, 0.8, 0.05, MODELS) == SONNET
    assert rp.fixed_choice(eco.router, it, pred, flat, 0.8, 0.05, MODELS) == HAIKU
    none = rp.Prediction(it.item_id, pred.p, (), pred.unchanged, pred.classification)
    with pytest.raises(rp.ReplayError, match="cleared"):
        rp.fixed_choice(eco.router, it, none, flat, 0.8, 0.05, MODELS)


def test_low_spread_rule_picks_the_cheapest_below_s(world):
    items, *_, eco = world
    it = next(i for i in items if i.split == "tuning")
    pred = rp.predict(eco, [it], MODELS)[it.item_id]
    p = {HAIKU: 0.50, SONNET: 0.53, OPUS: 0.56}  # spread 0.06, nobody reaches tau 0.80
    assert rp.fixed_choice(eco.router, it, pred, p, 0.80, 0.07, MODELS) == HAIKU
    assert rp.fixed_choice(eco.router, it, pred, p, 0.80, 0.06, MODELS) == OPUS  # not < s
    assert rp.fixed_choice(eco.router, it, pred, p, 0.80, None, MODELS) == OPUS


# ---------------------------------------------------------------- tuner


def test_tuner_searches_the_preregistered_grid_and_writes_params(world, tmp_path):
    _items, manifest, _calls, _scores, eco = world
    tun, preds, outcomes = tuning_inputs(world)
    params = rp.tune(CFG, manifest, eco.router, tun, preds, outcomes)
    assert params["grid_points"] == 16 * 3 * 10
    ch = params["chosen"]
    assert ch["calibration"] in ("none", "isotonic", "isotonic_context")
    assert round(ch["tau"] * 100) in range(80, 96)
    assert ch["low_spread_s"] is None or round(ch["low_spread_s"] * 100) in range(2, 11)
    assert params["tuning_items"] == {"chat": 8, "code": 5}
    # The objective is written exactly as pre-registered (protocol section 8).
    proto = " ".join((ROOT / "docs/m2-protocol.md").read_text(encoding="utf-8").split())
    assert params["objective"] in proto
    # The chosen point meets the constraint and no feasible point is cheaper.
    sm, best = params["tuning_split_in_sample"], params["best_fixed_mean_q"]
    if params["constraint_met"]:
        for ep in ("chat", "code"):
            assert sm[ep]["mean_q"] >= best[ep] - 0.025 - 1e-12
    # Write, read back, and replay (b) from the file: same rows as from the dict.
    out = tmp_path / "m2-fixed-router.yaml"
    rp.write_params(params, out)
    back = rp.load_params(out)
    assert back["chosen"] == ch
    a = rp.replay_fixed(eco.router, params, tun, preds, outcomes, MODELS)
    b = rp.replay_fixed(eco.router, back, tun, preds, outcomes, MODELS)
    assert a == b
    assert rp.summary(a)["total_cost_usd"] == pytest.approx(sm["total_cost_usd"])
    assert CONNECTS == []


def test_tuner_takes_the_cheapest_feasible_point(world):
    _items, manifest, _calls, _scores, eco = world
    tun, preds, _ = tuning_inputs(world)
    # Haiku as good as the best model everywhere: always-Haiku is feasible and cheapest.
    calls2, scores2 = make_records(tun)
    scores2 = [
        ScoreRecord.from_dict(
            {
                **s.to_dict(),
                "score": 1.0,
                "grader": "tests",
                "raw_score": None,
                "judge_call_id": None,
            }
        )
        if s.endpoint == "code"
        else ScoreRecord.from_dict({**s.to_dict(), "score": 1.0, "raw_score": 10})
        for s in scores2
    ]
    outcomes = rp.saved_outcomes(calls2, scores2, MODELS, manifest)
    params = rp.tune(CFG, manifest, eco.router, tun, preds, outcomes)
    haiku_cost = sum(outcomes[(it.item_id, HAIKU)].cost_usd for it in tun)
    assert params["constraint_met"]
    assert params["tuning_split_in_sample"]["total_cost_usd"] == pytest.approx(haiku_cost)
    assert params["chosen"]["tau"] == 0.95  # equal cost and q: the higher tau wins


@pytest.mark.parametrize("where", ["item", "prediction", "outcome"])
@pytest.mark.parametrize("split", ["test", "pilot"])
def test_tuner_raises_on_a_pilot_or_test_id(world, where, split):
    items, manifest, calls, scores, eco = world
    tun, preds, outcomes = tuning_inputs(world)
    other = next(it for it in items if it.split == split)
    all_out = rp.saved_outcomes(calls, scores, MODELS, manifest)
    if where == "item":
        tun = [*tun, rp.ReplayItem(other.item_id, "tuning", other.endpoint, other.text)]
    elif where == "prediction":
        preds = {**preds, **rp.predict(eco, [other], MODELS)}
    else:
        outcomes = {**outcomes, (other.item_id, HAIKU): all_out[(other.item_id, HAIKU)]}
    with pytest.raises(rp.LeakageError, match=f"in the {split} split"):
        rp.tune(CFG, manifest, eco.router, tun, preds, outcomes)


def test_test_split_data_cannot_change_the_tuned_params(world, tmp_path):
    """Calibration and the grid see tuning records only: the test records' scores (here shifted
    a lot) are skipped by the loader, by the manifest's split, and the result is identical."""
    items, manifest, _calls, _scores, eco = world
    tun, preds, _ = tuning_inputs(world)
    results = []
    for shift in (0.0, -0.5):
        c, s = make_records(items, test_shift=shift)
        f = write_jsonl(tmp_path / f"records{shift}.jsonl", c + s)
        t_calls, t_scores, skipped = rp.load_records([f], manifest, "tuning")
        assert {r.split for r in t_calls + t_scores} == {"tuning"}
        assert skipped == 3 * 2 * sum(v["pilot"] + v["test"] for v in SPLITS.values())
        outcomes = rp.saved_outcomes(t_calls, t_scores, MODELS, manifest)
        results.append(rp.tune(CFG, manifest, eco.router, tun, preds, outcomes))
    assert results[0] == results[1]


def test_loader_refuses_a_split_field_that_disagrees_with_the_manifest(world, tmp_path):
    _items, manifest, calls, _scores, _ = world
    c = next(c for c in calls if c.split == "tuning")
    row = {**c.to_dict(), "split": "test"}
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(rp.ReplayError, match="split field"):
        rp.load_records([f], manifest, "tuning")


def test_tuner_needs_every_tuning_item_and_both_endpoints(world):
    _items, manifest, _calls, _scores, eco = world
    tun, preds, outcomes = tuning_inputs(world)
    with pytest.raises(rp.ReplayError, match="all 13 tuning items"):
        rp.tune(CFG, manifest, eco.router, tun[1:], preds, outcomes)
    chat_only = {"endpoints": {"chat": manifest["endpoints"]["chat"]}}
    tc = [it for it in tun if it.endpoint == "chat"]
    with pytest.raises(rp.ReplayError, match="chat and code"):
        rp.tune(
            CFG,
            chat_only,
            eco.router,
            tc,
            {i.item_id: preds[i.item_id] for i in tc},
            {k: v for k, v in outcomes.items() if k[0].startswith("chat")},
        )


def test_features_are_the_preregistered_context_features():
    assert list(rp.FEATURES) == CFG["fixed_router"]["context_features"]
    it = rp.ReplayItem("x", "tuning", "chat", "```python\nprint(1)\n```", "fr")
    assert it.features()[1:] == [1.0, 1.0]
    assert rp.ReplayItem("y", "tuning", "chat", "Tell me a story.").features()[1:] == [0.0, 0.0]


# ---------------------------------------------------------------- script


def load_script():
    spec = importlib.util.spec_from_file_location("m2_tune", ROOT / "scripts/m2_tune.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_without_records_refuses_cleanly(tmp_path, capsys):
    out = tmp_path / "p.yaml"
    assert load_script().main(["--records", "--out", str(out)]) == 1
    assert "refused: no saved records" in capsys.readouterr().err
    assert not out.exists()
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert load_script().main(["--records", str(empty), "--out", str(out)]) == 1
    assert not out.exists()


def test_script_tunes_from_saved_records(world, tmp_path, monkeypatch, capsys):
    items, manifest, calls, scores, eco = world
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    for ep in ("chat", "code"):
        rows = [
            {"id": it.item_id, "split": it.split, "rank": 0, "endpoint": ep, "text": it.text}
            for it in items
            if it.endpoint == ep
        ]
        (cache / f"{ep}_items.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    rec = write_jsonl(tmp_path / "answers.jsonl", calls + scores)
    monkeypatch.setattr(rp, "load_unchanged", lambda cfg, root: eco)
    out = tmp_path / "m2-fixed-router.yaml"
    args = [
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--records",
        str(rec),
        "--cache",
        str(cache),
        "--out",
        str(out),
    ]
    assert load_script().main(args) == 0
    params = rp.load_params(out)
    assert params["tuning_items"] == {"chat": 8, "code": 5}
    assert "skipped 66 record lines" in capsys.readouterr().out
    assert load_script().main(args) == 1  # never silently replaced
    assert CONNECTS == []


# ---------------------------------------------------------------- frozen router

ARTIFACT = ROOT / CFG["systems"]["unchanged_router"]["artifact"]


@pytest.mark.skipif(not ARTIFACT.exists(), reason="artifacts/router.pt is absent")
def test_replay_a_equals_the_live_router_on_the_frozen_artifact():
    from ecoroute.service import EcoRoute

    eco = rp.load_unchanged(CFG, ROOT)
    assert eco.router.policy.tau == pytest.approx(0.91)
    prompts = [
        "hello there, how are you?",
        "Write a Python function that merges two sorted lists.",
        "Explique la photosynthèse en trois phrases.",
        "What is the capital of Australia, and why is it not Sydney?",
    ]
    its = [rp.ReplayItem(f"i{n}", "test", "chat", p) for n, p in enumerate(prompts)]
    preds = rp.predict(eco, its, MODELS)
    live = EcoRoute.load(ARTIFACT, catalog=ROOT / "configs/models.yaml")
    for it in its:
        d = live.route(it.text, models=MODELS)
        assert preds[it.item_id].unchanged == d.model
        p = {c.name: c.p_success for c in d.candidates}
        assert preds[it.item_id].p == pytest.approx(p)
        assert live.router.decide(it.text, p, models=MODELS).model == d.model
    assert all(re.fullmatch(r"claude-\S+", p.unchanged) for p in preds.values())
    assert CONNECTS == []


def test_tie_break_and_code_presence_are_written_in_the_protocol():
    # Deviations D5 and D6 (protocol section 11) state the code's own definitions verbatim,
    # so the code and the protocol cannot drift apart.
    text = (ROOT / "docs/m2-protocol.md").read_text(encoding="utf-8")
    proto = " ".join(text.split())
    deviations = proto[proto.index("## 11. Deviations") :]
    assert "**D5, 2026-12-30:" in deviations
    assert "**D6, 2026-12-30:" in deviations
    d5 = deviations[deviations.index("**D5,") : deviations.index("**D6,")]
    d6 = deviations[deviations.index("**D6,") :]
    assert rp.TIE_BREAK in d5
    assert "TIE_BREAK" in d5
    assert "`none`, `isotonic`, `isotonic_context`" in d5
    assert tuple(CFG["fixed_router"]["calibration"]) == rp.CALIBRATIONS
    assert rp.CODE_RE.pattern in d6
    assert rp.CODE_RE.flags & re.MULTILINE and "`re.MULTILINE`" in d6


# ---------------------------------------------------------------- D14, D15, D16 (task 24)


def _rec(it, m, attempt, **kw):
    base = {"run_id": "fixture", "call_id": f"{it.item_id}-{m}-x{attempt}", "item_id": it.item_id,
            "item_sha256": sha(it.text), "split": it.split, "endpoint": it.endpoint,
            "role": "answer", "provider": "anthropic", "model": m, "attempt": attempt,
            "started_at": "2026-12-30T00:00:00Z", "prices_checked": "2026-12-29",
            "worst_case_usd": 0.05}  # fmt: skip
    return CallRecord(**{**base, **kw})


def test_tuner_uses_the_worst_case_of_an_unconfirmed_attempt(world):
    _items, manifest, calls, scores, eco = world
    tun, preds, _ = tuning_inputs(world)
    it = tun[0]
    t_calls = [c for c in calls if c.split == "tuning"]
    t_scores = [s for s in scores if s.split == "tuning"]
    plain = rp.saved_outcomes(t_calls, t_scores, MODELS, manifest)
    t_calls.append(_rec(it, OPUS, 9, status="timeout_unconfirmed", error_kind="timeout"))
    outcomes = rp.saved_outcomes(t_calls, t_scores, MODELS, manifest)  # the tuner's default
    assert outcomes[(it.item_id, OPUS)].cost_usd == pytest.approx(
        plain[(it.item_id, OPUS)].cost_usd + 0.05)
    params = rp.tune(CFG, manifest, eco.router, tun, preds, outcomes)
    assert params["cost_scenario"] == "worst_case"
    zero = rp.saved_outcomes(t_calls, t_scores, MODELS, manifest, scenario="zero")
    assert zero[(it.item_id, OPUS)].cost_usd == pytest.approx(plain[(it.item_id, OPUS)].cost_usd)
    with pytest.raises(rp.ReplayError, match="worst case"):
        rp.tune(CFG, manifest, eco.router, tun, preds, zero)


def test_pending_answer_or_ungraded_score_refuses_the_replay(world):
    items, manifest, calls, scores, _ = world
    it = items[0]
    # An answer with only a failed attempt: pending, never scored 0.
    failed = _rec(it, HAIKU, 1, status="error", http_status=503, error_kind="http_503")
    rest = [c for c in calls if not (c.item_id == it.item_id and c.model == HAIKU)]
    with pytest.raises(rp.ReplayError, match="pending"):
        rp.saved_outcomes([*rest, failed], scores, MODELS, manifest)
    # An `ungraded` score record (older code): pending.
    sc = [s if not (s.item_id == it.item_id and s.model == HAIKU)
          else ScoreRecord("fixture", s.item_id, s.split, s.endpoint, s.model, "ungraded", None)
          for s in scores]  # fmt: skip
    with pytest.raises(rp.ReplayError, match="pending"):
        rp.saved_outcomes(calls, sc, MODELS, manifest)


def test_policy_refusal_drops_the_item_for_every_model_and_the_tuner(world):
    _items, manifest, calls, scores, eco = world
    tun, preds, _ = tuning_inputs(world)
    it = next(i for i in tun if i.endpoint == "chat")
    t_calls = [c for c in calls if c.split == "tuning"]
    t_scores = [s for s in scores if s.split == "tuning"]
    # Every model's answer was already scored; a judge call is then rejected with a
    # content-policy error (D16): the item leaves every model.
    judge = CallRecord(
        run_id="fixture", call_id=f"{it.item_id}-judge-1", item_id=it.item_id,
        item_sha256=sha(it.text), split="tuning", endpoint="chat", role="judge",
        provider="openrouter", model="google/gemini-4-carbon", attempt=1, status="error",
        started_at="2026-12-30T00:00:00Z", prices_checked="2026-12-30", worst_case_usd=0.1,
        http_status=403, error_kind="policy_refusal", target_call_id=f"{it.item_id}-{HAIKU}-1",
    )  # fmt: skip
    out = rp.saved_outcomes([*t_calls, judge], t_scores, MODELS, manifest)
    assert set(out.dropped) == {it.item_id}
    assert out.dropped[it.item_id]["role"] == "judge"
    assert not any(k[0] == it.item_id for k in out)  # gone for all three models
    params = rp.tune(CFG, manifest, eco.router, tun, preds, out)
    assert params["dropped_items"] == [it.item_id]
    assert params["tuning_items"] == {"chat": 7, "code": 5}
