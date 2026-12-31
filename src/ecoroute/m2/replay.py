"""Milestone 2 offline replay of the two EcoRoute routers, and the fixed router's tuner
(docs/m2-protocol.md, sections 2 and 8).

Every model answers every item once; the saved records (ecoroute.m2.schema) hold each answer's
sha256, billed cost and score. A replay makes no call at all: for each item a router picks a model,
and the item gets that model's saved answer, score and billed cost.

- (a) the unchanged router: artifacts/router.pt as frozen, profile balanced (tau 0.91), through
  the real decision code (EcoRoute.route, which calls Router.decide) on the human prompt.
- (b) the fixed router: the same predictions, calibrated per model (none / isotonic /
  isotonic_context), then the low-spread rule (max - min of the calibrated scores over the
  allowed pool < s: the cheapest allowed model), else Router.decide with the balanced profile
  and the tuned tau. Its parameters and fitted calibration live in configs/m2-fixed-router.yaml.

The clearance rule (rule 2) filters first in both: only models Router.decide marks `allowed`
can be picked, by the low-spread rule too.

Leakage guard: tune() accepts tuning items only. Every item, prediction and saved outcome it is
given is checked against the manifest's split field, and a pilot or test id raises LeakageError
before anything is computed, so calibration is fitted on tuning data only.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ecoroute.m2.schema import COST_SCENARIOS, CallRecord, ScoreRecord

# Protocol section 8, verbatim: written to configs/m2-fixed-router.yaml with the parameters.
OBJECTIVE = (
    "Tuning objective, on the tuning split only (60 chat + 20 code, all three models' saved "
    "answers): among the grid points whose mean q is >= (best fixed model's mean q - 0.025) on "
    "chat and on code separately, pick the lowest total billed cost (chat + code); ties go to the "
    "higher mean q, then the higher tau. If no grid point meets the constraint, pick the highest "
    "pooled mean q. Calibration is fitted on the tuning split too. The tuner refuses any test id."
)
# How the rest of the ties are broken (the protocol stops at tau): "higher mean q" is the pooled
# mean over all tuning items, and a tie left after tau goes to the earlier grid point, in the
# order calibration (as listed) then low-spread off before on, then s ascending.
TIE_BREAK = (
    "mean q = pooled mean over all tuning items; remaining ties: earlier grid point (calibration "
    "in the listed order, low-spread off before on, s ascending)"
)
FEATURES = {
    "log_prompt_chars": "natural log of the prompt's character count",
    "has_code": "1 if the prompt has a code fence or a line that looks like code (CODE_RE)",
    "language_fr": "1 if the manifest's language for the item is fr",
}
CODE_RE = re.compile(
    r"```|^\s*(?:def|class|import|from\s+\S+\s+import|#include|function|public|private|var|let|"
    r"const|return|assert|SELECT)\b|[{};]\s*$",
    re.MULTILINE,
)
CALIBRATIONS = ("none", "isotonic", "isotonic_context")


class ReplayError(ValueError):
    """The saved records or the inputs do not allow a replay."""


class LeakageError(ReplayError):
    """A pilot or test item reached the tuner."""


# ---------------------------------------------------------------- items and saved outcomes


@dataclass(frozen=True)
class ReplayItem:
    """One manifest item with its prompt text (memory only: the text is never written)."""

    item_id: str
    split: str
    endpoint: str
    text: str
    language: str = "en"

    def features(self) -> list[float]:
        return [
            math.log(max(1, len(self.text))),
            1.0 if CODE_RE.search(self.text) else 0.0,
            1.0 if self.language == "fr" else 0.0,
        ]


def manifest_index(manifest: Mapping) -> dict[str, dict]:
    """item id -> {endpoint, split, sha256, language} from reports/m2/manifest.json."""
    out: dict[str, dict] = {}
    for ep, sec in (manifest.get("endpoints") or {}).items():
        for row in sec.get("items", []):
            iid = str(row["id"])
            if iid in out:
                raise ReplayError(f"item {iid} appears twice in the manifest")
            out[iid] = {
                "endpoint": ep,
                "split": row["split"],
                "sha256": row["sha256"],
                "language": row.get("language") or "en",
            }
    return out


def items_from_cache(rows: Iterable[Mapping], manifest: Mapping, split: str) -> list[ReplayItem]:
    """ReplayItems of one split from the local cache rows (data/m2/cache/<endpoint>_items.jsonl).
    Rows of other splits are skipped by their manifest split; each kept text must match the
    manifest sha256. Order: endpoint, then the manifest rank."""
    index = manifest_index(manifest)
    out = []
    for r in rows:
        iid = str(r["id"])
        m = index.get(iid)
        if m is None:
            raise ReplayError(f"cache item {iid} is not in the manifest")
        if m["split"] != split:
            continue
        if hashlib.sha256(r["text"].encode("utf-8")).hexdigest() != m["sha256"]:
            raise ReplayError(f"cache text of item {iid} does not match the manifest sha256")
        out.append(
            (
                m["endpoint"],
                int(r.get("rank", 0)),
                ReplayItem(iid, split, m["endpoint"], r["text"], m["language"]),
            )
        )
    return [it for *_, it in sorted(out, key=lambda t: (t[0], t[1]))]


@dataclass(frozen=True)
class Outcome:
    """One model's saved result on one item: score and cost (all answer attempts) in one cost
    scenario (D14); `unconfirmed` counts the attempts whose billed cost is unconfirmed."""

    q: float
    cost_usd: float
    answer_sha256: str | None
    grader: str
    unconfirmed: int = 0


class Outcomes(dict):
    """saved_outcomes' result: (item id, model) -> Outcome, with `dropped` (D16: item id ->
    the call that dropped it) and the cost `scenario` used."""

    dropped: dict[str, dict[str, Any]]
    scenario: str


# ---------------------------------------------------------------- costs (D14) and drops (D16)

ZERO, WORST_CASE = "zero", "worst_case"  # D14: unconfirmed attempts at $0 / at their worst case
if set(COST_SCENARIOS) != {ZERO, WORST_CASE}:  # pragma: no cover - the frozen D14 value
    raise ImportError(f"pass_rule.unconfirmed_cost_scenarios is {COST_SCENARIOS!r}")
POLICY_REFUSAL_KIND = "policy_refusal"  # D16 (ecoroute.m2.harness writes it as error_kind)
_MISSING = object()


def guard_costs(guard: Mapping[str, Any] | None) -> dict[str, float | None]:
    """call id -> the billed USD the spending guard confirmed for it (float), or None while the
    guard still holds it at its worst case. From the guard's state file contents (`entries`,
    with each settled attempt's billed amount, e.g. an OpenRouter 200-with-error settled from
    the /api/v1/generation cost) and/or its summary (`flags`: `error_not_charged` is an
    OpenRouter HTTP error settled to $0). An empty mapping when nothing is known."""
    out: dict[str, float | None] = {}
    if not guard:
        return out
    for f in guard.get("flags") or []:
        if isinstance(f, Mapping) and f.get("flag") == "error_not_charged":
            out[str(f.get("call_id"))] = 0.0
    for cid, e in (guard.get("entries") or {}).items():
        if isinstance(e, Mapping) and e.get("status") == "settled" and e.get("billed") is not None:
            out[str(cid)] = float(e["billed"])
        else:
            out[str(cid)] = None
    return out


def attempt_cost(c: CallRecord, known: Mapping[str, float | None] | None = None
                 ) -> tuple[float, float | None]:  # fmt: skip
    """(billed USD, None) when the attempt's cost is confirmed, else (0.0, its worst case).

    Confirmed: the record's cost_usd (billed usage x prices); a connection never established
    (nothing sent, the reservation was cancelled); or the guard's settled amount (`known`, from
    guard_costs). Unconfirmed (D14): `timeout_unconfirmed`, an Anthropic HTTP error the guard
    holds, an OpenRouter 200-with-error without usage, and any failed attempt the guard does
    not show as settled (an error record without cost_usd and no guard information)."""
    if c.cost_usd is not None:
        return float(c.cost_usd), None
    if known:
        v = known.get(c.call_id, _MISSING)
        if isinstance(v, float):
            return v, None
    if c.status == "error" and c.error_kind == "connect_error":
        return 0.0, None
    return 0.0, float(c.worst_case_usd)


def scenario_cost(c: CallRecord, scenario: str, known: Mapping[str, float | None] | None = None
                  ) -> tuple[float, bool]:  # fmt: skip
    """(USD counted for the attempt in `scenario`, True if it is unconfirmed). zero: an
    unconfirmed attempt at $0; worst_case: at its worst_case_usd (an estimate)."""
    if scenario not in COST_SCENARIOS:
        raise ReplayError(f"unknown cost scenario {scenario!r} (one of {COST_SCENARIOS})")
    billed, worst = attempt_cost(c, known)
    if worst is None:
        return billed, False
    return (0.0 if scenario == ZERO else worst), True


def dropped_items(calls: Iterable[CallRecord]) -> dict[str, dict[str, Any]]:
    """D16: item id -> {system, role, status, http_status} of the first call (answer or judge,
    any system) rejected with a content-policy error. Such an item leaves every system."""
    out: dict[str, dict[str, Any]] = {}
    for c in calls:
        if c.error_kind == POLICY_REFUSAL_KIND and c.item_id not in out:
            out[c.item_id] = {"split": c.split, "endpoint": c.endpoint, "system": c.model,
                              "role": c.role, "status": c.status,
                              "http_status": c.http_status}  # fmt: skip
    return out


def saved_outcomes(
    calls: Iterable[CallRecord],
    scores: Iterable[ScoreRecord],
    models: Sequence[str],
    manifest: Mapping,
    *,
    scenario: str = WORST_CASE,
    guard: Mapping[str, Any] | None = None,
) -> Outcomes:
    """(item id, model) -> Outcome from the saved answer and score records of the pool models.

    The cost is the sum over every answer attempt (retries included) in the cost `scenario`
    (D14): billed cost, and each unconfirmed attempt at $0 (zero) or at its worst case
    (worst_case, the tuner's scenario, section 8). `guard`: the spending guard's state and/or
    summary (guard_costs), so a cost the guard confirmed counts as billed.
    D16: an item with a content-policy record (answer or judge, any system) is left out for
    every model (listed in `.dropped`). Pending (D10(b), D15): an answer without an ok record,
    an ok answer without a score, or an `ungraded` score refuses the replay (never q = 0).
    Records of other systems (OpenRouter Auto) and judge calls are otherwise ignored here.
    Every record's split and item sha256 must match the manifest."""
    if scenario not in COST_SCENARIOS:
        raise ReplayError(f"unknown cost scenario {scenario!r} (one of {COST_SCENARIOS})")
    calls, scores = list(calls), list(scores)
    known = guard_costs(guard)
    dropped = dropped_items(calls)
    index = manifest_index(manifest)
    pool = set(models)

    def check(rec, sha: str | None = None) -> None:
        m = index.get(rec.item_id)
        if m is None:
            raise ReplayError(f"record for item {rec.item_id} is not in the manifest")
        if rec.split != m["split"] or rec.endpoint != m["endpoint"]:
            raise ReplayError(f"record for item {rec.item_id}: split/endpoint differ from manifest")
        if sha is not None and sha != m["sha256"]:
            raise ReplayError(f"record for item {rec.item_id}: item_sha256 differs from manifest")

    cost: dict[tuple[str, str], float] = {}
    unconfirmed: dict[tuple[str, str], int] = {}
    answer: dict[tuple[str, str], str] = {}
    for c in calls:
        if c.role != "answer" or c.model not in pool:
            continue
        check(c, c.item_sha256)
        if c.item_id in dropped:
            continue
        if c.provider != "anthropic":
            raise ReplayError(f"answer of {c.model} on {c.item_id} is not from the Anthropic API")
        key = (c.item_id, c.model)
        usd, unconf = scenario_cost(c, scenario, known)
        cost[key] = cost.get(key, 0.0) + usd
        unconfirmed[key] = unconfirmed.get(key, 0) + int(unconf)
        if c.status == "ok":
            if key in answer:
                raise ReplayError(f"two ok answers of {c.model} on item {c.item_id}")
            answer[key] = c.answer_sha256
    no_ok = sorted(set(cost) - set(answer))
    if no_ok:
        raise ReplayError(f"{len(no_ok)} answer(s) are pending (no ok attempt yet), e.g. "
                          f"{no_ok[0]}: run the same stage again (D10(b))")  # fmt: skip
    out = Outcomes()
    out.dropped, out.scenario = dropped, scenario
    for s in scores:
        if s.model not in pool:
            continue
        check(s)
        if s.item_id in dropped:
            continue
        key = (s.item_id, s.model)
        if key in out:
            raise ReplayError(f"two scores of {s.model} on item {s.item_id}")
        if key not in cost:
            raise ReplayError(f"score of {s.model} on item {s.item_id} has no answer record")
        if s.grader == "ungraded":
            raise ReplayError(f"{s.model} on item {s.item_id} is ungraded: pending, never q = 0 "
                              "(D15(c)); run the same stage again")  # fmt: skip
        out[key] = Outcome(s.q, cost[key], answer.get(key), s.grader, unconfirmed[key])
    missing = sorted(set(cost) - set(out))
    if missing:
        raise ReplayError(f"{len(missing)} answer(s) have no score record (pending), e.g. "
                          f"{missing[0]}")  # fmt: skip
    return out


# ---------------------------------------------------------------- predictions (frozen router)


@dataclass(frozen=True)
class Prediction:
    """What the frozen router saw and decided on one item (decision (a))."""

    item_id: str
    p: Mapping[str, float]  # raw predicted P(correct) per pool model
    allowed: tuple[str, ...]  # pool models cleared for the prompt (rule 2), in pool order
    unchanged: str  # decision (a): the model the unchanged router picks
    classification: Any  # the privacy result, reused by the fixed router's decide


def predict(eco, items: Sequence[ReplayItem], models: Sequence[str]) -> dict[str, Prediction]:
    """Run the unchanged router (EcoRoute.route on the human prompt, the pool limited to the
    M2 models) and keep its decision and its predicted scores. No network: the predictor and
    encoder are local (scripts set HF_HUB_OFFLINE=1)."""
    out = {}
    for it in items:
        d = eco.route(it.text, models=list(models), models_reason="M2 pool")
        by = {c.name: c for c in d.candidates}
        if set(by) != set(models) or any(by[m].p_success is None for m in models):
            raise ReplayError(f"the router has no prediction for every pool model on {it.item_id}")
        allowed = tuple(m for m in models if by[m].allowed)
        if d.model not in allowed:  # Router.decide raises before this; kept as a check
            raise ReplayError(f"decision {d.model} on {it.item_id} is not cleared")
        out[it.item_id] = Prediction(
            it.item_id,
            {m: float(by[m].p_success) for m in models},
            allowed,
            d.model,
            d.confidentiality,
        )
    return out


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_unchanged(cfg: Mapping, root: str | Path = ".", catalog: str | Path | None = None):
    """EcoRoute loaded from the frozen artifact, after checking its sha256 and its balanced tau
    against configs/m2.yaml (systems.unchanged_router)."""
    from ecoroute.service import EcoRoute

    u = cfg["systems"]["unchanged_router"]
    root = Path(root)
    path = root / u["artifact"]
    if not path.exists():
        raise ReplayError(f"{u['artifact']} is missing")
    if sha256_file(path) != u["artifact_sha256"]:
        raise ReplayError(f"{u['artifact']}: sha256 differs from the pre-registered one")
    eco = EcoRoute.load(path, catalog=catalog or root / cfg["catalog"], policy=u["profile"])
    tau = eco.router.policy.tau
    if not math.isclose(tau, float(u["tau"]), abs_tol=1e-9):
        raise ReplayError(f"the artifact's {u['profile']} tau is {tau}, pre-registered {u['tau']}")
    return eco


# ---------------------------------------------------------------- calibration and the fixed router


def _iso_fit(x: np.ndarray, y: np.ndarray) -> tuple[list[float], list[float]]:
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(x, y)
    return [float(v) for v in iso.X_thresholds_], [float(v) for v in iso.y_thresholds_]


def _iso_apply(fit: Mapping, x: float) -> float:
    # Same as IsotonicRegression.predict with out_of_bounds="clip" (linear between thresholds).
    return float(np.interp(x, fit["x"], fit["y"]))


def fit_calibration(
    method: str,
    items: Sequence[ReplayItem],
    preds: Mapping[str, Prediction],
    outcomes: Mapping[tuple[str, str], Outcome],
    models: Sequence[str],
    alpha: float,
) -> dict:
    """Per model: isotonic regression of the observed q on the predicted score; for
    isotonic_context also a ridge regression (alpha) of q on [isotonic score, features]."""
    if method not in CALIBRATIONS:
        raise ReplayError(f"unknown calibration {method!r}")
    if method == "none":
        return {"method": "none"}
    from sklearn.linear_model import Ridge

    per: dict[str, dict] = {}
    for m in models:
        x = np.array([preds[it.item_id].p[m] for it in items], float)
        y = np.array([outcomes[(it.item_id, m)].q for it in items], float)
        ix, iy = _iso_fit(x, y)
        fit: dict[str, Any] = {"isotonic": {"x": ix, "y": iy}}
        if method == "isotonic_context":
            iso = np.interp(x, ix, iy)
            X = np.column_stack([iso, np.array([it.features() for it in items], float)])
            r = Ridge(alpha=alpha).fit(X, y)
            fit["ridge"] = {"coef": [float(v) for v in r.coef_], "intercept": float(r.intercept_)}
        per[m] = fit
    return {"method": method, "models": per}


def calibrate(cal: Mapping, item: ReplayItem, p: Mapping[str, float]) -> dict[str, float]:
    if cal["method"] == "none":
        return dict(p)
    out = {}
    for m, v in p.items():
        fit = cal["models"][m]
        s = _iso_apply(fit["isotonic"], v)
        if cal["method"] == "isotonic_context":
            r = fit["ridge"]
            s = float(np.clip(r["intercept"] + np.dot(r["coef"], [s, *item.features()]), 0, 1))
        out[m] = s
    return out


@dataclass(frozen=True)
class FixedParams:
    tau: float
    calibration: str
    low_spread_s: float | None  # None: the low-spread rule is off


def fixed_choice(
    router,
    item: ReplayItem,
    pred: Prediction,
    p_cal: Mapping[str, float],
    tau: float,
    low_spread_s: float | None,
    models: Sequence[str],
    profile: str = "balanced",
) -> str:
    """Decision (b) on one item. models is the pool, cheapest first (configs/m2.yaml)."""
    allowed = [m for m in models if m in pred.allowed]  # rule 2 first
    if not allowed:
        raise ReplayError(f"no pool model is cleared for item {item.item_id}")
    if low_spread_s is not None:
        vals = [p_cal[m] for m in allowed]
        if max(vals) - min(vals) < low_spread_s - 1e-12:
            return allowed[0]
    pol = replace(router.profiles[profile], tau=tau)
    d = router.decide(
        item.text, p_cal, classification=pred.classification, models=list(models), policy=pol
    )
    if d.model not in allowed:
        raise ReplayError(f"decision {d.model} on {item.item_id} is not cleared")
    return d.model


@dataclass(frozen=True)
class Row:
    item_id: str
    endpoint: str
    model: str
    q: float
    cost_usd: float
    answer_sha256: str | None


def pick(item: ReplayItem, model: str, outcomes: Mapping[tuple[str, str], Outcome]) -> Row:
    """The chosen model's saved answer, score and billed cost."""
    o = outcomes.get((item.item_id, model))
    if o is None:
        raise ReplayError(f"no saved outcome of {model} on item {item.item_id}")
    return Row(item.item_id, item.endpoint, model, o.q, o.cost_usd, o.answer_sha256)


def replay_unchanged(
    items: Sequence[ReplayItem],
    preds: Mapping[str, Prediction],
    outcomes: Mapping[tuple[str, str], Outcome],
) -> list[Row]:
    return [pick(it, preds[it.item_id].unchanged, outcomes) for it in items]


def replay_fixed(
    router,
    params: Mapping,
    items: Sequence[ReplayItem],
    preds: Mapping[str, Prediction],
    outcomes: Mapping[tuple[str, str], Outcome],
    models: Sequence[str],
) -> list[Row]:
    """Replay (b) with the parameters written by the tuner (load_params)."""
    ch = params["chosen"]
    rows = []
    for it in items:
        p = calibrate(params["calibration_fit"], it, preds[it.item_id].p)
        m = fixed_choice(router, it, preds[it.item_id], p, ch["tau"], ch["low_spread_s"], models)
        rows.append(pick(it, m, outcomes))
    return rows


def summary(rows: Sequence[Row]) -> dict:
    out: dict[str, Any] = {}
    for ep in sorted({r.endpoint for r in rows}):
        sel = [r for r in rows if r.endpoint == ep]
        out[ep] = {
            "n": len(sel),
            "mean_q": float(np.mean([r.q for r in sel])),
            "cost_usd": float(sum(r.cost_usd for r in sel)),
        }
    out["pooled_mean_q"] = float(np.mean([r.q for r in rows])) if rows else 0.0
    out["total_cost_usd"] = float(sum(r.cost_usd for r in rows))
    return out


# ---------------------------------------------------------------- tuner (tuning split only)


def _grid(spec: Mapping) -> list[float]:
    n = round((spec["stop"] - spec["start"]) / spec["step"])
    return [round(spec["start"] + i * spec["step"], 10) for i in range(n + 1)]


def guard_tuning_only(
    manifest: Mapping,
    items: Iterable[ReplayItem],
    preds: Mapping[str, Any],
    outcomes: Mapping[tuple[str, str], Any],
) -> None:
    """Raise LeakageError if any id given to the tuner is not a tuning id of the manifest."""
    index = manifest_index(manifest)
    ids = [("item", it.item_id) for it in items] + [("prediction", i) for i in preds]
    ids += [("outcome", i) for i, _ in outcomes]
    for kind, iid in ids:
        m = index.get(iid)
        if m is None:
            raise LeakageError(f"{kind} for item {iid}: not in the manifest")
        if m["split"] != "tuning":
            raise LeakageError(
                f"{kind} for item {iid}: the manifest puts it in the {m['split']} split; the "
                "tuner reads tuning items only"
            )
    for it in items:
        if it.split != "tuning":
            raise LeakageError(f"item {it.item_id} is marked {it.split}")


def tune(
    cfg: Mapping,
    manifest: Mapping,
    router,
    items: Sequence[ReplayItem],
    preds: Mapping[str, Prediction],
    outcomes: Mapping[tuple[str, str], Outcome],
) -> dict:
    """Full grid search of the pre-registered fix space on the tuning split (protocol section 8).
    Returns what configs/m2-fixed-router.yaml holds.

    `outcomes` should come from saved_outcomes (scenario worst_case: an unconfirmed tuning
    attempt counts at its worst case, D14). The items it dropped (D16, `outcomes.dropped`)
    leave the objective and the calibration; the rest of the tuning items must all be there."""
    guard_tuning_only(manifest, items, preds, outcomes)
    if getattr(outcomes, "scenario", WORST_CASE) != WORST_CASE:
        raise ReplayError("the tuner counts unconfirmed attempts at their worst case (D14)")
    dropped = set(getattr(outcomes, "dropped", {}) or {})
    items = [it for it in items if it.item_id not in dropped]
    models = list(cfg["models"])
    fr = cfg["fixed_router"]
    index = manifest_index(manifest)
    want = {i for i, m in index.items() if m["split"] == "tuning"} - dropped
    got = {it.item_id for it in items}
    if got != want:
        raise ReplayError(
            f"tuning needs all {len(want)} tuning items of the manifest, got {len(got)}"
        )
    endpoints = sorted({index[i]["endpoint"] for i in want})
    if endpoints != ["chat", "code"]:
        raise ReplayError(
            f"tuning needs chat and code tuning items (the constraint is per endpoint), manifest "
            f"has {endpoints}"
        )
    for it in items:
        for m in models:
            if (it.item_id, m) not in outcomes:
                raise ReplayError(f"no saved outcome of {m} on tuning item {it.item_id}")

    best_fixed = {}
    for ep in endpoints:
        sel = [it for it in items if it.endpoint == ep]
        best_fixed[ep] = max(
            float(np.mean([outcomes[(it.item_id, m)].q for it in sel])) for m in models
        )
    margin = float(fr["objective_margin"])
    taus = _grid(fr["tau_grid"])
    spreads: list[float | None] = [None] if fr["low_spread_off"] else []
    spreads += _grid(fr["low_spread_s_grid"])

    points = []
    fits = {}
    for method in fr["calibration"]:
        cal = fit_calibration(
            method, items, preds, outcomes, models, float(fr["context_ridge_alpha"])
        )
        fits[method] = cal
        p_cal = {it.item_id: calibrate(cal, it, preds[it.item_id].p) for it in items}
        # Decision without the low-spread rule, per tau; the rule only overrides it.
        base = {
            tau: {
                it.item_id: fixed_choice(
                    router, it, preds[it.item_id], p_cal[it.item_id], tau, None, models
                )
                for it in items
            }
            for tau in taus
        }
        for s in spreads:
            for tau in taus:
                rows = []
                for it in items:
                    m = base[tau][it.item_id]
                    if s is not None:
                        allowed = [x for x in models if x in preds[it.item_id].allowed]
                        vals = [p_cal[it.item_id][x] for x in allowed]
                        if max(vals) - min(vals) < s - 1e-12:
                            m = allowed[0]
                    rows.append(pick(it, m, outcomes))
                sm = summary(rows)
                ok = all(sm[ep]["mean_q"] >= best_fixed[ep] - margin - 1e-12 for ep in endpoints)
                points.append((len(points), method, s, tau, ok, sm))

    feasible = [p for p in points if p[4]]
    if feasible:
        key = lambda p: (round(p[5]["total_cost_usd"], 12), -p[5]["pooled_mean_q"], -p[3], p[0])
        chosen = min(feasible, key=key)
    else:
        key = lambda p: (-p[5]["pooled_mean_q"], p[0])
        chosen = min(points, key=key)
    _, method, s, tau, ok, sm = chosen
    ids = sorted(want)
    return {
        "protocol_version": cfg["protocol_version"],
        "protocol_doc": cfg["protocol_doc"],
        "written_by": "scripts/m2_tune.py (ecoroute.m2.replay.tune)",
        "profile": cfg["systems"]["fixed_router"]["profile"],
        "objective": OBJECTIVE,
        "tie_break": TIE_BREAK,
        "objective_margin": margin,
        "models": models,
        "tuning_items": {ep: sum(1 for i in ids if index[i]["endpoint"] == ep) for ep in endpoints},
        "tuning_ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
        "dropped_items": sorted(dropped),  # D16: ids only
        "cost_scenario": WORST_CASE,  # D14: unconfirmed tuning attempts at their worst case
        "grid_points": len(points),
        "feasible_points": len(feasible),
        "constraint_met": bool(ok),
        "chosen": {"tau": float(tau), "calibration": method, "low_spread_s": s},
        "best_fixed_mean_q": best_fixed,
        # Measured on the tuning split, in-sample (calibration fitted on the same items): a
        # tuning figure, never a result. Results come only from the test split.
        "tuning_split_in_sample": sm,
        "features": FEATURES,
        "calibration_fit": fits[method],
    }


def write_params(params: Mapping, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    head = (
        "# Milestone 2 fixed router (b): tuned on the tuning split only (docs/m2-protocol.md, 8).\n"
        "# Written by scripts/m2_tune.py; do not edit by hand.\n"
    )
    Path(path).write_text(
        head + yaml.safe_dump(dict(params), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )


def load_params(path: str | Path) -> dict:
    p = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ch = p.get("chosen") if isinstance(p, dict) else None
    if not ch or ch.get("calibration") not in CALIBRATIONS:
        raise ReplayError(f"{path}: not a fixed-router parameter file")
    return p


def load_records(
    paths: Iterable[str | Path], manifest: Mapping, split: str
) -> tuple[list[CallRecord], list[ScoreRecord], int]:
    """CallRecords and ScoreRecords of one split from JSONL files (one record per line).

    A line is selected by its item id's split in the manifest, before it is parsed into a record:
    records of other splits are skipped (counted, returned third) and never reach the caller. A
    line whose own split field disagrees with the manifest raises."""
    import json

    index = manifest_index(manifest)
    calls, scores, skipped = [], [], 0
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                d = json.loads(line)
                m = index.get(str(d.get("item_id")))
                if m is None:
                    raise ReplayError(f"{Path(path).name}:{n}: item is not in the manifest")
                if m["split"] != split:
                    skipped += 1
                    continue
                if d.get("split") != split:
                    raise ReplayError(f"{Path(path).name}:{n}: split field differs from manifest")
                if "grader" in d:
                    scores.append(ScoreRecord.from_dict(d))
                else:
                    calls.append(CallRecord.from_dict(d))
    return calls, scores, skipped
