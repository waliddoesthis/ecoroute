"""Milestone 2 statistics (docs/m2-protocol.md, section 10 and the MDE table).

Paired bootstrap over items: D_F = mean(q_E - q_F) and R_F = sum(c_E) / sum(c_F) (a ratio of sums
inside every resample), two-sided percentile intervals. One endpoint uses ONE set of resample
indices for every system and every fixed model, so all its comparisons are paired the same way.
The outcome comes from the verdict functions of ecoroute.m2.schema; nothing here re-implements them.

An ungraded item (q None) is pending (D10(b), D15(c)): it is never scored 0, and any pending item
refuses the analysis (PendingError), so no verdict is computed while a grade is missing.
`pass_rule.ungraded_score` keeps its frozen value 0.0 but applies to no case. Every result table has the "Always Haiku 5.5" row (`always_row`), whatever F* is.

Numpy only. No network.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from ecoroute.m2.schema import PREREGISTERED, ConfigError, endpoint_verdict, overall_verdict

Interval = tuple[float, float]

# Candidate test sizes (configs/m2.yaml split.sizes), chosen by the user after the pilot.
SIZES: dict[str, dict[str, int]] = {
    "100": {"chat": 100, "code": 30},
    "200": {"chat": 200, "code": 60},
    "400": {"chat": 400, "code": 100},
}


@dataclass(frozen=True)
class Settings:
    """Pass-rule and MDE settings. Defaults are the pre-registered values."""

    resamples: int = PREREGISTERED["pass_rule.bootstrap_resamples"]
    seed: int = PREREGISTERED["pass_rule.bootstrap_seed"]
    level: float = PREREGISTERED["pass_rule.ci_level"]
    delta: float = PREREGISTERED["pass_rule.delta"]
    cost_ratio_max: float = PREREGISTERED["pass_rule.cost_ratio_max"]
    fixed_order: tuple[str, ...] = tuple(PREREGISTERED["pass_rule.fixed_order"])
    fallback: str = PREREGISTERED["pass_rule.fallback_f_star"]
    ungraded_score: float = PREREGISTERED["pass_rule.ungraded_score"]
    always_row: str = PREREGISTERED["always_row"]
    primary: str = PREREGISTERED["systems.primary"]
    mde_factor: float = PREREGISTERED["mde.factor"]
    chat_sd: tuple[float, ...] = tuple(PREREGISTERED["mde.chat_sd"])
    code_discordant: tuple[float, ...] = tuple(PREREGISTERED["mde.code_discordant"])
    sizes: dict[str, dict[str, int]] = field(default_factory=lambda: dict(SIZES))


def settings_from_config(cfg: dict, **overrides: Any) -> Settings:
    """Settings from a config returned by ecoroute.m2.schema.load_config (configs/m2.yaml).

    The only way a run builds its Settings (F1). It refuses any override, a config that did not
    come through load_config (which checks the pre-registered values), and a result that differs
    from the pre-registered Settings() in any field, the size grid included."""
    if overrides:
        raise ConfigError(
            f"stats settings come from configs/m2.yaml only; overrides refused: {sorted(overrides)}"
        )
    if not isinstance(cfg, dict) or "_catalog_entries" not in cfg:
        raise ConfigError("stats settings need a config returned by ecoroute.m2.schema.load_config")
    pr, mde = cfg["pass_rule"], cfg["mde"]
    sizes = cfg.get("split", {}).get("sizes") or SIZES
    out = Settings(
        resamples=int(pr["bootstrap_resamples"]),
        seed=int(pr["bootstrap_seed"]),
        level=float(pr["ci_level"]),
        delta=float(pr["delta"]),
        cost_ratio_max=float(pr["cost_ratio_max"]),
        fixed_order=tuple(pr["fixed_order"]),
        fallback=pr["fallback_f_star"],
        ungraded_score=float(pr["ungraded_score"]),
        always_row=cfg["always_row"],
        primary=cfg["systems"]["primary"],
        mde_factor=float(mde["factor"]),
        chat_sd=tuple(float(x) for x in mde["chat_sd"]),
        code_discordant=tuple(float(x) for x in mde["code_discordant"]),
        sizes={str(k): {"chat": int(v["chat"]), "code": int(v["code"])} for k, v in sizes.items()},
    )
    if out != Settings():
        diff = [f.name for f in fields(Settings) if getattr(out, f.name) != getattr(Settings(), f.name)]
        raise ConfigError(f"stats settings differ from the pre-registered values: {diff}")
    return out


# ---------------------------------------------------------------- inputs


@dataclass(frozen=True)
class SystemData:
    """One system's per-item scores and billed costs on one endpoint, in the shared item order.

    `q`: score in [0, 1] per item. None (ungraded) is pending and refused (D15(c), never 0).
    `cost`: billed USD per item (never an estimate). `retries` and `timeouts_unconfirmed` are
    counts for the report."""

    q: Sequence[float | None]
    cost: Sequence[float]
    retries: int = 0
    timeouts_unconfirmed: int = 0


class PendingError(ValueError):
    """An item has no real grade yet (pending, D10(b), D15): no verdict is computed."""


def quality_array(q: Sequence[float | None], ungraded_score: float = 0.0) -> tuple[np.ndarray, int]:
    """(q as floats, number of ungraded items: always 0). An ungraded item (None) is pending
    (D10(b), D15(c)) and raises PendingError: it is never scored as `ungraded_score` or 0.
    `ungraded_score` stays in the signature only (frozen at 0.0, it applies to no case)."""
    out = np.empty(len(q), dtype=float)
    ungraded = 0
    for i, v in enumerate(q):
        if v is None:
            raise PendingError(
                f"q[{i}] is pending (ungraded): no verdict while any grade is pending (D15(c))"
            )
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise TypeError(f"q[{i}] must be a number in [0, 1] or None, got {v!r}")
        if not (math.isfinite(v) and 0.0 <= v <= 1.0):
            raise ValueError(f"q[{i}] must be in [0, 1], got {v!r}")
        out[i] = float(v)
    return out, ungraded


def cost_array(cost: Sequence[float]) -> np.ndarray:
    c = np.asarray(cost, dtype=float)
    if c.ndim != 1 or not np.all(np.isfinite(c)) or np.any(c < 0):
        raise ValueError("cost must be a 1-d sequence of finite, non-negative billed USD")
    return c


# ---------------------------------------------------------------- bootstrap


def bootstrap_indices(n: int, resamples: int, seed: int) -> np.ndarray:
    """(resamples, n) item indices drawn with replacement; the same seed gives the same indices."""
    if n < 1 or resamples < 1:
        raise ValueError("need at least one item and one resample")
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def percentile_interval(samples: np.ndarray, level: float) -> Interval:
    """Two-sided percentile interval at `level` (0.90 gives the 5th and 95th percentiles)."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    a = (1.0 - level) / 2.0
    lo, hi = np.percentile(samples, [100.0 * a, 100.0 * (1.0 - a)])
    return float(lo), float(hi)


def ratio_of_sums(
    c_e: np.ndarray, c_f: np.ndarray, idx: np.ndarray | None = None
) -> np.ndarray | float:
    """sum(c_E) / sum(c_F); with `idx` (resamples, n), one ratio of sums per resample."""
    if idx is None:
        den = float(c_f.sum())
        if den <= 0:
            raise ValueError("cost ratio undefined: the fixed model's total cost is 0")
        return float(c_e.sum()) / den
    den = c_f[idx].sum(axis=1)
    if np.any(den <= 0):
        raise ValueError("cost ratio undefined: a resample has a fixed-model total cost of 0")
    return c_e[idx].sum(axis=1) / den


@dataclass(frozen=True)
class Comparison:
    """E (any system) against one fixed model F: point estimates and 90% CIs."""

    d: float
    d_ci: Interval
    r: float
    r_ci: Interval


def compare(
    q_e: np.ndarray,
    c_e: np.ndarray,
    q_f: np.ndarray,
    c_f: np.ndarray,
    idx: np.ndarray,
    level: float,
) -> Comparison:
    """D_F and R_F with their percentile intervals, both from the same resample indices `idx`."""
    diff = q_e - q_f
    return Comparison(
        d=float(diff.mean()),
        d_ci=percentile_interval(diff[idx].mean(axis=1), level),
        r=ratio_of_sums(c_e, c_f),
        r_ci=percentile_interval(ratio_of_sums(c_e, c_f, idx), level),
    )


# ---------------------------------------------------------------- result tables


@dataclass(frozen=True)
class SystemRow:
    system: str
    n: int
    mean_q: float
    total_cost: float
    cost_per_item: float
    ungraded: int
    retries: int
    timeouts_unconfirmed: int
    vs: dict[str, Comparison]  # against each fixed model, in fixed_order


@dataclass(frozen=True)
class EndpointResult:
    endpoint: str
    n: int
    rows: list[SystemRow]  # fixed models first (always_row among them), then the others
    primary: str
    f_star: str
    outcome: str
    resamples: int
    seed: int
    level: float

    def row(self, system: str) -> SystemRow:
        for r in self.rows:
            if r.system == system:
                return r
        raise KeyError(system)


def analyse_endpoint(
    endpoint: str, systems: dict[str, SystemData], settings: Settings | None = None
) -> EndpointResult:
    """All systems of one endpoint against every fixed model, and the primary system's outcome.

    `systems` must contain every fixed model (so the always row too) and the primary system, all
    with the same items in the same order."""
    s = settings or Settings()
    missing = [m for m in (*s.fixed_order, s.always_row, s.primary) if m not in systems]
    if missing:
        raise ValueError(f"{endpoint}: missing systems {missing!r}")
    data: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    n = None
    for name, sd in systems.items():
        q, ungraded = quality_array(sd.q, s.ungraded_score)
        c = cost_array(sd.cost)
        if len(q) != len(c):
            raise ValueError(f"{endpoint}/{name}: {len(q)} scores but {len(c)} costs")
        if n is None:
            n = len(q)
        elif len(q) != n:
            raise ValueError(
                f"{endpoint}/{name}: {len(q)} items, expected {n} (same items for all)"
            )
        data[name] = (q, c, ungraded)
    assert n is not None
    idx = bootstrap_indices(n, s.resamples, s.seed)  # one set for every comparison of this endpoint

    order = list(s.fixed_order) + [k for k in systems if k not in s.fixed_order]
    rows = []
    for name in order:
        q, c, ungraded = data[name]
        vs = {f: compare(q, c, data[f][0], data[f][1], idx, s.level) for f in s.fixed_order}
        rows.append(
            SystemRow(
                system=name,
                n=n,
                mean_q=float(q.mean()),
                total_cost=float(c.sum()),
                cost_per_item=float(c.mean()),
                ungraded=ungraded,
                retries=int(systems[name].retries),
                timeouts_unconfirmed=int(systems[name].timeouts_unconfirmed),
                vs=vs,
            )
        )
    prim = next(r for r in rows if r.system == s.primary)
    f_star, outcome = endpoint_verdict(
        {f: c.d_ci for f, c in prim.vs.items()},
        {f: c.r_ci for f, c in prim.vs.items()},
        s.fixed_order,
        s.delta,
        s.cost_ratio_max,
        s.fallback,
    )
    return EndpointResult(
        endpoint, n, rows, s.primary, f_star, outcome, s.resamples, s.seed, s.level
    )


@dataclass(frozen=True)
class Analysis:
    chat: EndpointResult
    code: EndpointResult
    overall: str


def analyse(
    chat: dict[str, SystemData], code: dict[str, SystemData], settings: Settings | None = None
) -> Analysis:
    """Both endpoints and the overall verdict (chat primary; code can only block by failing)."""
    c = analyse_endpoint("chat", chat, settings)
    k = analyse_endpoint("code", code, settings)
    return Analysis(c, k, overall_verdict(c.outcome, k.outcome))


def table_rows(result: EndpointResult) -> list[dict[str, Any]]:
    """Flat rows for a report table, one per system; the always row is always present."""
    out = []
    for r in result.rows:
        row: dict[str, Any] = {
            "system": r.system,
            "n": r.n,
            "mean_q": r.mean_q,
            "total_cost_usd": r.total_cost,
            "cost_per_item_usd": r.cost_per_item,
            "ungraded": r.ungraded,
            "retries": r.retries,
            "timeouts_unconfirmed": r.timeouts_unconfirmed,
        }
        for f, c in r.vs.items():
            row[f"D_{f}"] = c.d
            row[f"D_{f}_ci"] = c.d_ci
            row[f"R_{f}"] = c.r
            row[f"R_{f}_ci"] = c.r_ci
        out.append(row)
    return out


# ---------------------------------------------------------------- MDE


def mde(sd: float, n: int, factor: float = PREREGISTERED["mde.factor"]) -> float:
    """Minimum detectable paired difference: factor x SD_d / sqrt(n) (80% power, one-sided 0.05)."""
    if n < 1 or not (math.isfinite(sd) and sd >= 0):
        raise ValueError("need n >= 1 and a finite SD >= 0")
    return factor * sd / math.sqrt(n)


def code_sd(discordant: float) -> float:
    """SD_d of a binary paired difference, taken as sqrt(discordant fraction) by the protocol."""
    if not 0.0 <= discordant <= 1.0:
        raise ValueError("discordant fraction must be in [0, 1]")
    return math.sqrt(discordant)


def mde_table(settings: Settings | None = None) -> list[dict[str, Any]]:
    """For each candidate size, the smallest quality difference it can detect under the
    pre-registered assumptions (chat SD_d values; code discordant fractions)."""
    s = settings or Settings()
    rows = []
    for size, n in s.sizes.items():
        rows.append(
            {
                "size": f"{n['chat']}+{n['code']}",
                "key": size,
                "n_chat": n["chat"],
                "n_code": n["code"],
                "chat": {sd: mde(sd, n["chat"], s.mde_factor) for sd in s.chat_sd},
                "code": {p: mde(code_sd(p), n["code"], s.mde_factor) for p in s.code_discordant},
            }
        )
    return rows


def paired_sd(
    q_a: Sequence[float | None], q_b: Sequence[float | None], ungraded_score: float = 0.0
) -> float:
    """Sample SD (ddof 1) of the per-item paired differences q_a - q_b (a pending item raises
    PendingError)."""
    a, _ = quality_array(q_a, ungraded_score)
    b, _ = quality_array(q_b, ungraded_score)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("need two paired sequences of the same length, at least 2 items")
    return float(np.std(a - b, ddof=1))


def mde_from_measured_sd(
    sd_chat: float, sd_code: float, settings: Settings | None = None
) -> list[dict[str, Any]]:
    """After the pilot: the MDE of each candidate size from the measured SD of paired differences."""
    s = settings or Settings()
    return [
        {
            "size": f"{n['chat']}+{n['code']}",
            "key": size,
            "chat": mde(sd_chat, n["chat"], s.mde_factor),
            "code": mde(sd_code, n["code"], s.mde_factor),
        }
        for size, n in s.sizes.items()
    ]


def format_mde_table(settings: Settings | None = None) -> str:
    """The protocol's MDE table as text (3 decimals)."""
    s = settings or Settings()
    chat_h = " / ".join(f"{x:g}" for x in s.chat_sd)
    code_h = " / ".join(f"{x:g}" for x in s.code_discordant)
    lines = [f"size     | chat SD {chat_h} | code disc {code_h}"]
    for r in mde_table(s):
        chat = " / ".join(f"{v:.3f}" for v in r["chat"].values())
        code = " / ".join(f"{v:.3f}" for v in r["code"].values())
        lines.append(f"{r['size']:<8} | {chat} | {code}")
    return "\n".join(lines)
