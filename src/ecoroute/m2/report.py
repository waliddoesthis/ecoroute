"""Milestone 2 report (docs/m2-protocol.md, sections 7, 10 and 11; .agent/PLAN.md task 10).

build_report() turns the saved run records (ecoroute.m2.schema CallRecord and ScoreRecord) and the
offline replay rows of the two EcoRoute routers (ecoroute.m2.replay.Row) into one report: per
endpoint, one row per fixed model ("Always Haiku 5.5" always among them, U8), the fixed router (E,
primary), the unchanged router and OpenRouter Auto; mean quality, the cost the providers billed,
D_F and R_F against every fixed model with their 90% paired-bootstrap CIs (ecoroute.m2.stats),
F* and the verdict per endpoint and overall. The verdict comes from ecoroute.m2.schema
(endpoint_verdict through stats.analyse_endpoint, and overall_verdict); nothing here re-implements
the rule. The stats settings come only from load_config through settings_from_config (F1).

Costs are billed: usage the provider returned x prices checked on the record's date (cost_usd),
summed over every answer attempt of the item (retries included). D14: an attempt whose billed
cost is unconfirmed (timeout_unconfirmed, an Anthropic HTTP error the guard holds, an OpenRouter
200-with-error without usage, any failed attempt without a cost the guard confirmed) is counted
in two scenarios, `zero` ($0) and `worst_case` (its reserved worst case, an estimate, labelled
so). The whole analysis runs once per scenario; a verdict (each endpoint's, and the overall one)
stands only where both scenarios give it (schema.scenario_verdict), else INCONCLUSIVE. With no
unconfirmed attempt the two scenarios are the same and every cost is billed.

Pending (D10(c), D15(c)): an answer without an ok record, an ok answer without a score, or an
`ungraded` score refuses the report (ReportError): a failed request is never scored 0. D16: an
item with a content-policy record (answer or judge, any system) leaves every system; it is listed
by id. The D12 rule (a cost FAIL against an F* not shown equal is INCONCLUSIVE) is in
schema.verdict, used through stats.analyse_endpoint.

When a cost ratio is undefined (a fixed model's billed total is $0, e.g. the dry run, whose fake
providers bill nothing) the ratio and the verdict are reported as NOT COMPUTED, with the reason;
the quality differences and their CIs are still reported.

No prompt or answer text is read or written here: records hold ids and sha256 hashes only.
render_markdown() and write_report() produce the .md and .json files. A dry-run report is marked
DRY RUN / NOT A RESULT and is refused under reports/ (it belongs in data/m2/ or a scratch dir).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ecoroute.m2 import replay as rp
from ecoroute.m2 import stats
from ecoroute.m2.billing import FEE_SOURCE
from ecoroute.m2.clients import AUTO_MODEL
from ecoroute.m2.schema import (
    COST_SCENARIOS,
    CallRecord,
    ScoreRecord,
    overall_verdict,
    scenario_verdict,
    select_reference,
)

REPORT_VERSION = 2
NOT_COMPUTED = "NOT COMPUTED"
DRY_RUN_BANNER = (
    "DRY RUN / NOT A RESULT: fake providers, synthetic items, $0 billed. Nothing in this file "
    "measures any model or router, and no figure in it may be quoted."
)
FIXED_ROUTER, UNCHANGED_ROUTER = "fixed_router", "unchanged_router"
ZERO, WORST = rp.ZERO, rp.WORST_CASE
# Hard stops as ecoroute.m2.harness records them (error_kind): the D7 codes, and HARD_PREFIX +
# the client's short code for every D10(d) request error.
HARD_STOP_KINDS = ("judge_reasoning_over_bound", "auto_served_outside_allowed_models")
HARD_PREFIX = "hard_"
HARD_STOP_RULE = (
    "D10(d): HTTP 400, 401, 403 and 404 and every other non-retryable 4xx (402, 405, 413, 422, "
    "...) on any call (answer, Auto, judge, preflight), also when the code arrives inside an "
    "OpenRouter 200 body (D9(d)): recorded as hard_http_<status>; an error inside a 200 body "
    "without a usable code (hard_error_in_200_bad_code) or an unusable response (hard_<code>); "
    "D7(c) judge_reasoning_over_bound; D7(d) auto_served_outside_allowed_models"
)
REFUSAL_KIND = "refusal"  # D9(a): ok answer, error_kind refusal or refusal_<category>
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()  # an answer with no text
# D13 (docs/m2-protocol.md): the code dataset, read 2026-12-30.
MBPPPLUS = {
    "hf_id": "evalplus/mbppplus",
    "url": "https://huggingface.co/datasets/evalplus/mbppplus",
    "revision": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
    "licence": "Apache-2.0",
    "attribution": ("MBPP+ (EvalPlus), evalplus/mbppplus, "
                    "https://huggingface.co/datasets/evalplus/mbppplus (Apache-2.0)"),
}  # fmt: skip


def is_hard_stop_kind(kind: str | None) -> bool:
    """The error_kind of a recorded hard stop (same rule as ecoroute.m2.harness)."""
    return kind is not None and (kind in HARD_STOP_KINDS or kind.startswith(HARD_PREFIX))

# OpenRouter Auto billing, as recorded in .agent/PLAN.md (U2), read 2026-12-30.
AUTO_PRICE_SOURCES = (
    ("https://openrouter.ai/docs/guides/routing/routers/auto-router", "2026-12-30",
     "no additional fee for the Auto Router; standard rate of the selected model"),
    ("https://openrouter.ai/docs/cookbook/administration/usage-accounting", "2026-12-30",
     "usage.cost: the total amount charged to the account (the billed figure used here)"),
    ("https://openrouter.ai/pricing", "2026-12-30",
     "routing through openrouter/auto adds no fee"),
)  # fmt: skip

# .agent/PLAN.md, "Known limits (for the report)", plus what this report itself cannot do.
KNOWN_LIMITS = (
    ("Sandbox: model code can read the /task test files and the nonce, and could fake a pass in "
    "assert mode. zlib.decompress has no size cap (sandbox.py). A 900 s wall cap applies per task."),
    ("Name masking misses plurals (\"Claudes\"), \"googleapis.com\" and spaced letters; ordinary "
    "text is sometimes masked (\"Sonnet 18\", \"Opus 131\", \"Mistral wind\")."),
    ("The percentile bootstrap under-covers by about 1 point (false-PASS rate 4.4-6.8% against "
    "5% nominal in simulation)."),
    ("The spending cap is hard only while the billed cost is <= the reserved worst case; if a "
    "provider bills more, the overshoot is bounded by the in-flight excess (a few cents for chat)."),
    ("The judge is one model; its agreement with the user's grades on 40 answers (human check) "
    "is reported separately."),
    ("OpenRouter Auto picks its own reasoning effort per request; whether a request field "
    "overrides it is not documented, so Auto is not run at a fixed effort."),
    ("There is no OpenRouter counterpart of the Anthropic 5.6 migration guides; Auto's request "
    "settings follow OpenRouter's parameters page only."),
    ("OpenRouter returns summarized thinking for Claude models: it is never graded (only the "
    "final text is), and the bill is the same."),
    ("MBPP+ is likely in every model's pre-training data (contamination, a ceiling risk that is "
    "the same for every system)."),
    ("The two cost scenarios (D14) are uniform: every unconfirmed attempt at $0, or every one at "
    "its worst case; mixed or adversarial assignments are not computed."),
    ("The API adds input tokens it does not document (e.g. a system prompt while thinking); the "
    "spending guard's input allowance covers them by assumption, checked by the preflight only."),
    ("Anthropic's refusal billing categories (refusals-and-fallback/pricing, read 2026-12-30) "
    "can change; an unknown category is billed and flagged."),
    ("The tokenizer ratio 1.3 used for worst cases is approximate (Opus guide: \"up to about 35 "
    "percent more tokens\")."),
    ("A judge 200 refusal (content_filter) holds no score, so it stays pending under D15(a) "
    "until the user decides."),
    ("An Anthropic policy 400/403 stops the run on every resume (D16: no documented rule), while "
    "the same decline through Auto (OpenRouter refusal 403) drops the item: the outcome depends "
    "on which call comes first."),
    ("An OpenRouter moderation or guardrail 403 without a policy error_type stops the run on "
    "every resume (D10(d))."),
    "A persistent 429 keeps its request pending: no verdict until it succeeds.",
    ("A failed attempt whose cost the spending guard confirmed only from OpenRouter's "
    "/api/v1/generation lookup has no cost in its record; without the guard's state file entries "
    "the report counts it as unconfirmed (both scenarios)."),
)


class ReportError(ValueError):
    """The records do not allow a report (missing scores, unconfirmed cost, bad output path)."""


# ---------------------------------------------------------------- labels and metadata


def model_label(name: str) -> str:
    """claude-haiku-5-5 -> "Haiku 5.5" (the protocol's short names, no vendor prefix)."""
    parts = name.split("-")
    if parts and parts[0] == "claude":
        parts = parts[1:]
    words = [p for p in parts if not p.isdigit()]
    nums = [p for p in parts if p.isdigit()]
    return " ".join(w.capitalize() for w in words) + (f" {'.'.join(nums)}" if nums else "")


def system_label(system: str, cfg: Mapping) -> str:
    if system in cfg["models"]:
        return f"Always {model_label(system)}"
    if system == FIXED_ROUTER:
        prof = cfg["systems"]["fixed_router"]["profile"]
        return f"Fixed router (E, primary, {prof})"
    if system == UNCHANGED_ROUTER:
        u = cfg["systems"]["unchanged_router"]
        return f"Unchanged router (frozen, {u['profile']}, tau {u['tau']})"
    if system == AUTO_MODEL:
        return "OpenRouter Auto (secondary)"
    return system


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_DEV_RE = re.compile(r"^\*\*(D\d+), (\d{4}-\d{2}-\d{2}): (.+?)\*\*", re.MULTILINE)


def deviations(protocol_text: str) -> list[dict[str, str]]:
    """The dated entries of the protocol's section 11 (id, date, title), in order."""
    return [{"id": m[1], "date": m[2], "title": m[3].strip()} for m in _DEV_RE.finditer(protocol_text)]


def price_sources(cfg: Mapping, judge_prices: Mapping | None = None) -> list[dict[str, Any]]:
    """Where every price came from and when it was read (rule 5)."""
    out = []
    for name in cfg["models"]:
        e = cfg["_catalog_entries"][name]
        out.append({
            "what": f"{name} (Anthropic API, billed usage x these prices)",
            "price_in_per_mtok": e.get("price_in_per_mtok"),
            "price_out_per_mtok": e.get("price_out_per_mtok"),
            "checked": str(e.get("prices_checked")),
            "source": e.get("price_source"),
        })  # fmt: skip
    if judge_prices:
        out.append({
            "what": f"judge {judge_prices['name']} (OpenRouter, billed usage.cost)",
            "price_in_per_mtok": judge_prices["price_in_per_mtok"],
            "price_out_per_mtok": judge_prices["price_out_per_mtok"],
            "checked": judge_prices["prices_checked"],
            "source": judge_prices["price_source"],
        })  # fmt: skip
    for url, checked, what in AUTO_PRICE_SOURCES:
        out.append({"what": f"OpenRouter Auto: {what}", "checked": checked, "source": url})
    url, _, rest = FEE_SOURCE.partition(" (read ")
    out.append({"what": "OpenRouter card fee on credit purchases (not in any per-item cost)",
                "checked": rest.rstrip(")"), "source": url})  # fmt: skip
    return out


# ---------------------------------------------------------------- records -> per-item data


@dataclass(frozen=True)
class _Cell:
    q: float  # a real grade (judge or tests); pending items never get here
    cost: dict[str, float]  # cost scenario -> USD, all answer attempts (D14)
    retries: int
    unconfirmed: int  # attempts whose billed cost is unconfirmed


def _answer_cells(
    calls: Iterable[CallRecord], scores: Iterable[ScoreRecord], systems: Sequence[str],
    split: str, known: Mapping[str, float | None], dropped: Mapping[str, Any],
) -> tuple[dict[tuple[str, str], _Cell], dict[str, str], dict[str, str]]:  # fmt: skip
    """(item, system) -> cost per scenario and score of the answering systems (fixed models,
    Auto), dropped items (D16) left out; item -> endpoint; item -> item sha256. Raises
    ReportError while any request is pending (D10(c), D15(c))."""
    pool = set(systems)
    cost: dict[tuple[str, str], dict[str, float]] = {}
    unconf: dict[tuple[str, str], int] = {}
    retries: dict[tuple[str, str], int] = {}
    ok: set[tuple[str, str]] = set()
    endpoint: dict[str, str] = {}
    item_sha: dict[str, str] = {}
    for c in calls:
        if c.split != split or c.role != "answer" or c.model not in pool or c.item_id in dropped:
            continue
        key = (c.item_id, c.model)
        per = cost.setdefault(key, dict.fromkeys(COST_SCENARIOS, 0.0))
        u = False
        for s in COST_SCENARIOS:
            usd, u = rp.scenario_cost(c, s, known)
            per[s] += usd
        unconf[key] = unconf.get(key, 0) + int(u)
        retries[key] = retries.get(key, 0) + (1 if c.attempt > 1 else 0)
        if c.status == "ok":
            ok.add(key)
        if endpoint.setdefault(c.item_id, c.endpoint) != c.endpoint:
            raise ReportError(f"item {c.item_id} has records on two endpoints")
        if item_sha.setdefault(c.item_id, c.item_sha256) != c.item_sha256:
            raise ReportError(f"item {c.item_id} has two different item sha256")
    pending = sorted(set(cost) - ok)
    if pending:
        raise ReportError(
            f"{len(pending)} answer(s) are pending (no ok attempt yet), e.g. {pending[0]}: no "
            "verdict while any request is pending (D10(c)); run the same stage again"
        )
    out: dict[tuple[str, str], _Cell] = {}
    for s in scores:
        if s.split != split or s.model not in pool or s.item_id in dropped:
            continue
        key = (s.item_id, s.model)
        if key in out:
            raise ReportError(f"two scores of {s.model} on item {s.item_id}")
        if key not in cost:
            raise ReportError(f"score of {s.model} on item {s.item_id} has no answer record")
        if s.grader == "ungraded" or s.score is None:
            raise ReportError(
                f"{s.model} on item {s.item_id} is ungraded: pending, never q = 0 (D15(c)); no "
                "verdict while any grade is pending"
            )
        out[key] = _Cell(float(s.score), cost[key], retries[key], unconf[key])
    missing = sorted(set(cost) - set(out))
    if missing:
        raise ReportError(f"{len(missing)} answer(s) have no score record (pending grade), e.g. "
                          f"{missing[0]}: no verdict while any grade is pending")  # fmt: skip
    return out, endpoint, item_sha


def collect(
    cfg: Mapping,
    calls: Sequence[CallRecord],
    scores: Sequence[ScoreRecord],
    routers: Mapping[str, Sequence[Any]],
    split: str,
    known: Mapping[str, float | None] | None = None,
) -> tuple[dict[str, dict[str, dict[str, stats.SystemData]]], dict[str, list[dict[str, Any]]],
           dict[str, dict[str, Any]]]:  # fmt: skip
    """Per cost scenario and endpoint: system -> stats.SystemData in one shared item order
    (sorted item ids); the per-item audit rows (ids, sha256, q, billed cost, the worst case of
    unconfirmed attempts and router choices; no text); and the dropped items (D16).

    `routers` maps fixed_router / unchanged_router to replay rows (ecoroute.m2.replay.Row): each
    row's model must be a fixed model whose own saved score and cost (scenario zero) the router
    gets; its cost in each scenario is that model's. `known`: replay.guard_costs."""
    known = known or {}
    models = list(cfg["models"])
    split_calls = [c for c in calls if c.split == split]
    dropped = rp.dropped_items(split_calls)
    auto = any(c.model == AUTO_MODEL and c.role == "answer" for c in split_calls)
    answering = models + ([AUTO_MODEL] if auto else [])
    cells, endpoint, item_sha = _answer_cells(split_calls, scores, answering, split, known,
                                              dropped)  # fmt: skip
    for name in routers:
        if name not in (FIXED_ROUTER, UNCHANGED_ROUTER):
            raise ReportError(f"unknown router {name!r}")
    if FIXED_ROUTER not in routers:
        raise ReportError("the fixed router (E, primary) has no replay rows")

    by_scenario: dict[str, dict[str, dict[str, stats.SystemData]]] = {s: {} for s in COST_SCENARIOS}
    audit: dict[str, list[dict[str, Any]]] = {}
    for ep in ("chat", "code"):
        ids = sorted(i for i, e in endpoint.items() if e == ep)
        if not ids:
            raise ReportError(f"no {ep} items in the {split} split")
        sysdata: dict[str, dict[str, stats.SystemData]] = {s: {} for s in COST_SCENARIOS}
        rows_out = [{"item_id": i, "item_sha256": item_sha[i], "q": {}, "billed_usd": {},
                     "unconfirmed_worst_case_usd_estimate": {}, "choice": {}}
                    for i in ids]  # fmt: skip

        def add(name: str, cs: list[_Cell], sysdata=sysdata) -> None:
            for s in COST_SCENARIOS:
                sysdata[s][name] = stats.SystemData(
                    [c.q for c in cs], [c.cost[s] for c in cs],
                    retries=sum(c.retries for c in cs),
                    timeouts_unconfirmed=sum(c.unconfirmed for c in cs))  # fmt: skip

        for m in answering:
            miss = [i for i in ids if (i, m) not in cells]
            if miss:
                raise ReportError(f"{m} has no answer or score on {len(miss)} {ep} item(s) "
                                  "(pending: no verdict, D10(c))")  # fmt: skip
            cs = [cells[(i, m)] for i in ids]
            add(m, cs)
            for r, c in zip(rows_out, cs):
                r["q"][m], r["billed_usd"][m] = c.q, c.cost[ZERO]
                if c.unconfirmed:
                    r["unconfirmed_worst_case_usd_estimate"][m] = c.cost[WORST] - c.cost[ZERO]
        for name, rrows in routers.items():
            by = {r.item_id: r for r in rrows if r.endpoint == ep and r.item_id not in dropped}
            if set(by) != set(ids):
                raise ReportError(f"{name}: replay rows do not cover the {ep} items exactly")
            cs = []
            for r, i in zip(rows_out, ids):
                row = by[i]
                if row.model not in models:
                    raise ReportError(f"{name} picked {row.model!r} on {i}: not a pool model")
                c = cells[(i, row.model)]
                if not (math.isclose(row.cost_usd, c.cost[ZERO], abs_tol=1e-12)
                        and math.isclose(row.q, c.q, abs_tol=1e-12)):  # fmt: skip
                    raise ReportError(f"{name} row on {i} differs from {row.model}'s saved outcome")
                cs.append(c)
                r["choice"][name] = row.model
            add(name, cs)
        for s in COST_SCENARIOS:
            by_scenario[s][ep] = sysdata[s]
        audit[ep] = rows_out
    return by_scenario, audit, dropped


# ---------------------------------------------------------------- analysis


def _ci(ci: Sequence[float] | None) -> list[float] | None:
    return None if ci is None else [float(ci[0]), float(ci[1])]


def _analyse_endpoint(ep: str, sysdata: Mapping[str, stats.SystemData],
                      settings: stats.Settings) -> dict[str, Any]:  # fmt: skip
    """stats.analyse_endpoint (and through it schema.endpoint_verdict). If a cost ratio is
    undefined (a fixed model billed $0 in total, or in a resample), the quality comparisons are
    still computed with the same resample indices; R, its CI and the verdict are NOT COMPUTED."""
    try:
        res = stats.analyse_endpoint(ep, dict(sysdata), settings)
    except ValueError as err:
        if "cost ratio undefined" not in str(err):
            raise
        return _quality_only(ep, sysdata, settings, str(err))
    rows = []
    for r in res.rows:
        rows.append({
            "system": r.system, "n": r.n, "mean_q": r.mean_q,
            "billed_total_usd": r.total_cost, "billed_per_item_usd": r.cost_per_item,
            "ungraded": r.ungraded, "retries": r.retries,
            "timeouts_unconfirmed": r.timeouts_unconfirmed,
            "vs": {f: {"d": c.d, "d_ci": _ci(c.d_ci), "r": c.r, "r_ci": _ci(c.r_ci)}
                   for f, c in r.vs.items()},
        })  # fmt: skip
    return {"endpoint": ep, "n": res.n, "primary": res.primary, "f_star": res.f_star,
            "outcome": res.outcome, "outcome_note": None, "rows": rows,
            "resamples": res.resamples, "seed": res.seed, "level": res.level}  # fmt: skip


def _quality_only(ep: str, sysdata: Mapping[str, stats.SystemData], s: stats.Settings,
                  why: str) -> dict[str, Any]:  # fmt: skip
    data = {k: stats.quality_array(v.q, s.ungraded_score) for k, v in sysdata.items()}
    costs = {k: stats.cost_array(v.cost) for k, v in sysdata.items()}
    n = len(next(iter(data.values()))[0])
    idx = stats.bootstrap_indices(n, s.resamples, s.seed)
    order = list(s.fixed_order) + [k for k in sysdata if k not in s.fixed_order]
    rows = []
    for name in order:
        q, ungraded = data[name]
        vs = {}
        for f in s.fixed_order:
            diff = q - data[f][0]
            vs[f] = {"d": float(diff.mean()),
                     "d_ci": _ci(stats.percentile_interval(diff[idx].mean(axis=1), s.level)),
                     "r": None, "r_ci": None}  # fmt: skip
        rows.append({
            "system": name, "n": n, "mean_q": float(q.mean()),
            "billed_total_usd": float(costs[name].sum()),
            "billed_per_item_usd": float(costs[name].mean()),
            "ungraded": ungraded, "retries": int(sysdata[name].retries),
            "timeouts_unconfirmed": int(sysdata[name].timeouts_unconfirmed), "vs": vs,
        })  # fmt: skip
    prim = next(r for r in rows if r["system"] == s.primary)
    f_star = select_reference({f: tuple(v["d_ci"]) for f, v in prim["vs"].items()},
                              s.fixed_order, s.delta, s.fallback)  # fmt: skip
    note = (f"cost ratio undefined ({why.split(': ', 1)[-1]}); the pre-registered rule needs the "
            "90% CI of R_F*, so no verdict is computed")  # fmt: skip
    return {"endpoint": ep, "n": n, "primary": s.primary, "f_star": f_star,
            "outcome": NOT_COMPUTED, "outcome_note": note, "rows": rows,
            "resamples": s.resamples, "seed": s.seed, "level": s.level}  # fmt: skip


def _mde(ep: str, res: Mapping[str, Any], sysdata: Mapping[str, stats.SystemData],
         s: stats.Settings) -> dict[str, Any]:  # fmt: skip
    """MDE at this run's n: under the pre-registered SD_d assumptions, and from the measured SD_d
    of E - F* (paired; every q a real grade)."""
    n = res["n"]
    if ep == "chat":
        assumed = [{"assumption": f"SD_d {sd:g}", "mde": stats.mde(sd, n, s.mde_factor)}
                   for sd in s.chat_sd]  # fmt: skip
    else:
        assumed = [{"assumption": f"discordant fraction {p:g} (SD_d {stats.code_sd(p):.3f})",
                    "mde": stats.mde(stats.code_sd(p), n, s.mde_factor)}
                   for p in s.code_discordant]  # fmt: skip
    measured = None
    if n >= 2:
        sd = stats.paired_sd(sysdata[s.primary].q, sysdata[res["f_star"]].q, s.ungraded_score)
        measured = {"sd_d": sd, "mde": stats.mde(sd, n, s.mde_factor)}
    return {"n": n, "factor": s.mde_factor, "delta": s.delta, "assumed": assumed,
            "measured_e_vs_f_star": measured}  # fmt: skip


def judge_unparsed(calls: Sequence[CallRecord], scores: Sequence[ScoreRecord],
                   split: str) -> dict[str, int]:
    """D15(d): per system, the judge replies of `split` that did not parse, in every round.

    Read from the records, nothing else persisted (no judge text): a judge attempt with status
    ok returned a reply; the reply that parsed is the judge_call_id of its ScoreRecord, so every
    other ok judge attempt is a reply that did not parse (parse retries and later rounds alike).
    The system is the answer call the judge graded (target_call_id); every system that answered
    a chat item of the split is listed, 0 included."""
    cs = [c for c in calls if c.split == split]
    answers = {c.call_id: c.model for c in cs if c.role == "answer"}
    parsed = {s.judge_call_id for s in scores if s.grader == "judge" and s.judge_call_id}
    out = {c.model: 0 for c in cs if c.role == "answer" and c.endpoint == "chat"}
    for c in cs:
        if c.role == "judge" and c.status == "ok" and c.call_id not in parsed:
            m = answers.get(c.target_call_id or "", "unknown")
            out[m] = out.get(m, 0) + 1
    return dict(sorted(out.items()))


def _counts(calls: Sequence[CallRecord], scores: Sequence[ScoreRecord], split: str,
            known: Mapping[str, float | None], dropped: Mapping[str, Any]) -> dict:  # fmt: skip
    cs = [c for c in calls if c.split == split]
    sc = [s for s in scores if s.split == split]
    judge = [c for c in cs if c.role == "judge"]
    hard = [c for c in cs if is_hard_stop_kind(c.error_kind)]
    codes: dict[str, int] = {}
    for c in hard:
        codes[c.error_kind] = codes.get(c.error_kind, 0) + 1

    def billed(sel: Iterable[CallRecord]) -> float:
        return float(sum(rp.attempt_cost(c, known)[0] for c in sel))

    unconf = {}
    for role in ("answer", "judge"):
        rows = [(c, rp.attempt_cost(c, known)[1]) for c in cs if c.role == role]
        rows = [(c, w) for c, w in rows if w is not None]
        unconf[role] = {"attempts": len(rows),
                        ZERO: {"usd": 0.0},
                        WORST: {"usd_estimate": float(sum(w for _, w in rows))}}  # fmt: skip
    kept = [c for c in cs if c.item_id not in dropped]
    return {
        "attempts": len(cs),
        "answer_attempts": sum(1 for c in cs if c.role == "answer"),
        "judge_attempts": len(judge),
        "retries": sum(1 for c in cs if c.attempt > 1),
        "timeouts_unconfirmed": sum(1 for c in cs if c.status == "timeout_unconfirmed"),
        "unconfirmed": unconf,  # D14: per role, the attempts and their cost in each scenario
        "http_errors": sum(1 for c in cs if c.status == "error" and (c.http_status or 0) >= 400),
        "refusals": sum(1 for c in cs if c.status == "ok" and c.error_kind is not None and (
            c.error_kind == REFUSAL_KIND or c.error_kind.startswith(REFUSAL_KIND + "_"))),
        "stopped_at_limit": sum(1 for c in cs if c.error_kind == "stop_at_limit"),
        "stopped_at_limit_without_text": sum(1 for c in cs if c.error_kind == "stop_at_limit"
                                             and c.answer_sha256 == EMPTY_SHA256),
        "hard_stopped": len(hard),
        "hard_stop_codes": dict(sorted(codes.items())),
        "hard_stops_4xx": sum(1 for c in hard if c.http_status is not None
                              and 400 <= c.http_status <= 499),
        "policy_refusals": sum(1 for c in cs if c.error_kind == rp.POLICY_REFUSAL_KIND),
        "dropped_items": len(dropped),
        "scores": len(sc),
        "judge_unparsed": judge_unparsed(calls, scores, split),  # D15(d), per system
        "pending": 0,  # the report refuses while any request or grade is pending
        "judge_billed_usd": billed(c for c in judge if c.item_id not in dropped),
        "answers_billed_usd": billed(c for c in kept if c.role == "answer"),
        "dropped_billed_usd": billed(c for c in cs if c.item_id in dropped),
    }


def _primary_vs_f_star(e: Mapping[str, Any]) -> dict[str, Any]:
    row = next(r for r in e["rows"] if r["system"] == e["primary"])
    return row["vs"][e["f_star"]]


def _statement(overall: str, chat: Mapping[str, Any], cfg: Mapping, dry_run: bool,
               unconfirmed: int = 0) -> str:
    """``unconfirmed``: attempts in the run whose billing is unconfirmed (D14). "Measured" is
    used only when there is none and the chat cost scenarios are identical (CLAUDE.md rule 1)."""
    base = ("Per docs/PRODUCT.md (Milestone 2), marketing of savings continues only on PASS. "
            "FAIL: we say so plainly and stop at Milestone 2; the chat product then competes on "
            "simplicity, not savings. INCONCLUSIVE: no savings claim is made.")  # fmt: skip
    if dry_run:
        return ("DRY RUN: not a result. No saving of any kind is claimed or may be quoted. " + base)
    if overall == "PASS":
        f = chat["f_star"]
        c = _primary_vs_f_star(chat)
        w = chat.get("worst_case_estimate")
        baseline = system_label(f, cfg)
        if w is None and not unconfirmed:  # every cost billed: a measured figure
            lo, hi = c["r_ci"]
            return (f"Overall PASS. Measured on the chat test split (billed costs): "
                    f"R = {c['r']:.3f} [90% CI {lo:.3f}, {hi:.3f}] against {baseline}, i.e. a "
                    f"measured saving of {1 - c['r']:.1%} [90% CI {1 - hi:.1%}, {1 - lo:.1%}] "
                    "with that baseline. No savings figure is claimed for code. " + base)  # fmt: skip
        # CLAUDE.md rule 1: with any unconfirmed attempt, whichever scenario is quoted, the
        # figure rests on an assumption about those attempts: an estimate, with its baseline.
        if w is None:
            how = ("billed costs; the chat cost scenarios are identical, but the run has "
                   "attempts whose billing is unconfirmed")
            why = (f"the run has {unconfirmed} attempt(s) whose billing is unconfirmed (D14), "
                   "so its costs are not all billed")
        else:  # D14: quote the smaller of the two savings (the larger R)
            cw = _primary_vs_f_star(w)
            if cw["r"] > c["r"]:
                c = cw
                how = ("the worst-case scenario: billed costs, with the unconfirmed attempts at "
                       "their worst case: an estimate for those attempts; the smaller of the two "
                       "scenario savings")
                why = "it counts every attempt whose billing is unconfirmed at its reserved worst case (D14)"
            else:
                how = ("the $0 scenario: billed costs, with the unconfirmed attempts at $0; the "
                       "smaller of the two scenario savings")
                why = "it counts every attempt whose billing is unconfirmed at $0, an assumption (D14)"
        lo, hi = c["r_ci"]
        return (f"Overall PASS. Estimated on the chat test split ({how}): R = {c['r']:.3f} "
                f"[90% CI {lo:.3f}, {hi:.3f}] against {baseline}, i.e. an estimated "
                f"saving of {1 - c['r']:.1%} [90% CI {1 - hi:.1%}, {1 - lo:.1%}] with that "
                f"baseline ({baseline}). Estimate, not measured: {why}. "
                "No savings figure is claimed for code. " + base)  # fmt: skip
    if overall == "FAIL":
        return ("Overall FAIL: EcoRoute did not meet the pre-registered rule. No saving is "
                "claimed; savings marketing stops here. " + base)  # fmt: skip
    if overall == "INCONCLUSIVE":
        return "Overall INCONCLUSIVE: no savings claim is made. " + base
    return f"Overall verdict {overall}: no savings claim is made. " + base


def build_report(
    cfg: dict,
    calls: Sequence[CallRecord],
    scores: Sequence[ScoreRecord],
    routers: Mapping[str, Sequence[Any]],
    *,
    split: str,
    run_id: str,
    protocol_path: str | Path,
    dry_run: bool = False,
    guard_summary: Mapping[str, Any] | None = None,
    judge_prices: Mapping[str, Any] | None = None,
    notes: Sequence[str] = (),
    generated: str | None = None,
    guard_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The report as a JSON-ready dict. `cfg` must come from ecoroute.m2.schema.load_config.

    `guard_summary` (SpendGuard.summary()) and `guard_state` (the guard's state file contents,
    optional) let a failed attempt's cost that the guard confirmed (an OpenRouter HTTP error
    settled to $0; with the state, any settled amount, e.g. the /api/v1/generation cost of a
    200-with-error) count as billed; any other failed attempt without a recorded cost is
    unconfirmed and counted in both D14 scenarios."""
    settings = stats.settings_from_config(cfg)  # F1: the only way; refuses anything else
    if not dry_run and split != "test":
        raise ReportError("a result report is made on the test split only (protocol section 4)")
    calls, scores = list(calls), list(scores)
    known = rp.guard_costs({"flags": (guard_summary or {}).get("flags") or [],
                            "entries": (guard_state or {}).get("entries") or {}})  # fmt: skip
    sysdata, audit, dropped = collect(cfg, calls, scores, routers, split, known)
    endpoints: dict[str, dict[str, Any]] = {}
    for ep in ("chat", "code"):
        zero = _analyse_endpoint(ep, sysdata[ZERO][ep], settings)
        differ = any(list(sysdata[ZERO][ep][k].cost) != list(sysdata[WORST][ep][k].cost)
                     for k in sysdata[ZERO][ep])  # fmt: skip
        worst = _analyse_endpoint(ep, sysdata[WORST][ep], settings) if differ else zero
        if worst["f_star"] != zero["f_star"]:  # pragma: no cover - F* depends on quality only
            raise ReportError(f"{ep}: F* differs between the cost scenarios")
        outs = {ZERO: zero["outcome"], WORST: worst["outcome"]}
        res = dict(zero)
        res["outcome"] = (NOT_COMPUTED if NOT_COMPUTED in outs.values()
                          else scenario_verdict(outs))  # fmt: skip
        res["outcome_by_scenario"] = outs
        res["scenarios_differ"] = differ
        res["worst_case_estimate"] = None
        if differ:
            for r in worst["rows"]:
                r["label"] = system_label(r["system"], cfg)
            res["worst_case_estimate"] = {
                "label": ("estimate: every unconfirmed attempt at its reserved worst case "
                          "(D14); every other cost billed"),
                "primary": worst["primary"], "f_star": worst["f_star"],
                "outcome": worst["outcome"],
                "outcome_note": worst["outcome_note"], "rows": worst["rows"],
            }  # fmt: skip
            if outs[ZERO] != outs[WORST]:
                note = (f"the two cost scenarios disagree (unconfirmed attempts at $0: "
                        f"{outs[ZERO]}; at their worst case, an estimate: {outs[WORST]}), so the "
                        f"verdict is {res['outcome']} (D14)")  # fmt: skip
                res["outcome_note"] = "; ".join(x for x in (res["outcome_note"], note) if x)
        res["mde"] = _mde(ep, res, sysdata[ZERO][ep], settings)
        for r in res["rows"]:
            r["label"] = system_label(r["system"], cfg)
        if not any(r["system"] == settings.always_row for r in res["rows"]):
            raise ReportError(f"{ep}: the {settings.always_row} row is missing")  # U8
        endpoints[ep] = res
    overall_by: dict[str, str] = {}
    for s in COST_SCENARIOS:  # D14: each scenario's own overall verdict
        o = (endpoints["chat"]["outcome_by_scenario"][s], endpoints["code"]["outcome_by_scenario"][s])
        overall_by[s] = NOT_COMPUTED if NOT_COMPUTED in o else overall_verdict(*o)
    overall = (NOT_COMPUTED if NOT_COMPUTED in overall_by.values()
               else scenario_verdict(overall_by))  # fmt: skip
    protocol_path = Path(protocol_path)
    protocol_text = protocol_path.read_text(encoding="utf-8")
    g = dict(guard_summary or {})
    counts = _counts(calls, scores, split, known, dropped)
    return {
        "report_version": REPORT_VERSION,
        "run_id": run_id,
        "split": split,
        "dry_run": bool(dry_run),
        "not_a_result": bool(dry_run),
        "generated": generated or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "protocol": {"path": cfg["protocol_doc"], "version": cfg["protocol_version"],
                     "sha256": sha256_file(protocol_path)},
        "unchanged_router_sha256": cfg["systems"]["unchanged_router"]["artifact_sha256"],
        "pass_rule": {"delta": settings.delta, "cost_ratio_max": settings.cost_ratio_max,
                      "ci_level": settings.level, "resamples": settings.resamples,
                      "seed": settings.seed, "fixed_order": list(settings.fixed_order),
                      "fallback_f_star": settings.fallback, "primary": settings.primary,
                      "primary_endpoint": cfg["pass_rule"]["primary_endpoint"]},
        "always_row": settings.always_row,
        "labels": {k: system_label(k, cfg) for k in
                   [*cfg["models"], FIXED_ROUTER, UNCHANGED_ROUTER, AUTO_MODEL]},
        "endpoints": endpoints,
        "overall": overall,
        "overall_by_scenario": overall_by,
        "cost_scenarios": {ZERO: "every unconfirmed attempt at $0",
                           WORST: "estimate: every unconfirmed attempt at its reserved worst case"},
        "statement": _statement(overall, endpoints["chat"], cfg, dry_run,
                                sum(v["attempts"] for v in counts["unconfirmed"].values())),
        "cost_basis": ("usage returned by the provider x prices checked on the record's "
                       "date, summed over every answer attempt of the item (retries included); "
                       "OpenRouter Auto: billed usage.cost; judge cost is grading cost, reported "
                       "apart and in no system's cost"),
        "hard_stop_rule": HARD_STOP_RULE,
        "dropped": [{"item_id": i, **d} for i, d in sorted(dropped.items())],
        "run_totals": {
            "billed_usd": g.get("spent_usd"),
            "held_usd_estimate": g.get("held_usd"),
            "held_label": ("estimate, worst case of attempts whose billing is unconfirmed; "
                           "never part of a result"),
            "max_usd": g.get("max_usd"),
        },
        "counts": counts,
        "prices": price_sources(cfg, judge_prices),
        "deviations": deviations(protocol_text),
        "known_limits": list(KNOWN_LIMITS),
        "notes": list(notes),
        "data": {
            "chat": {"dataset": cfg["datasets"]["chat"]["name"],
                     "licence": cfg["datasets"]["chat"]["licence"],
                     "attribution": ("allenai/WildChat-1M, "
                                     "https://huggingface.co/datasets/allenai/WildChat-1M "
                                     "(ODC-BY: attribution required)")},
            "code": {"dataset": (f"{cfg['datasets']['code']['name']} (dry-run placeholder)"
                                 if dry_run else cfg["datasets"]["code"]["name"]),
                     "hf_id": MBPPPLUS["hf_id"], "revision": MBPPPLUS["revision"],
                     "licence": (cfg["datasets"]["code"]["choices"]
                                 .get(cfg["datasets"]["code"]["name"], {}).get("licence")
                                 or MBPPPLUS["licence"]),
                     "attribution": MBPPPLUS["attribution"],
                     "choices": cfg["datasets"]["code"]["choices"]},
        },
        "items": audit,
    }


# ---------------------------------------------------------------- rendering


def _f(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:.6f}"


def _with_ci(v: float | None, ci: Sequence[float] | None, nd: int = 3) -> str:
    if v is None or ci is None:
        return NOT_COMPUTED.lower()
    return f"{v:+.{nd}f} [{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def _ratio_ci(v: float | None, ci: Sequence[float] | None) -> str:
    if v is None or ci is None:
        return "undefined (not computed)"
    return f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def render_markdown(rep: Mapping[str, Any]) -> str:
    lab = rep["labels"]
    pr = rep["pass_rule"]
    pct = f"{pr['ci_level']:.0%}"
    out: list[str] = []
    title = f"# Milestone 2 report: {rep['run_id']} ({rep['split']} split)"
    if rep["dry_run"]:
        title = f"# DRY RUN / NOT A RESULT. Milestone 2 report: {rep['run_id']}"
    out += [title, ""]
    if rep["dry_run"]:
        out += [f"> **{DRY_RUN_BANNER}**", ""]
    p = rep["protocol"]
    out += [
        (f"Generated {rep['generated']}. Protocol `{p['path']}` version {p['version']}, "
        f"sha256 `{p['sha256']}`. Unchanged router artifact sha256 `{rep['unchanged_router_sha256']}`."),
        "",
        "Every cost in the result tables is **billed**: " + rep["cost_basis"] + ". No cost in a "
        "result is an estimate, except in the worst-case scenario (D14), which is shown only when "
        "an attempt's billed cost is unconfirmed and is labelled estimate.",
        "",
        "## Verdict",
        "",
        (f"Pre-registered rule (protocol section 10): E = {lab[pr['primary']]}; delta = "
        f"{pr['delta']}; PASS iff lower(D_F*) >= -delta and upper(R_F*) <= {pr['cost_ratio_max']}; "
        f"{pct} paired-bootstrap percentile CIs, {pr['resamples']:,} resamples, seed {pr['seed']}. "
        "D12: a cost FAIL becomes INCONCLUSIVE when lower(D_F*) <= +delta < upper(D_F*). D14: the "
        "verdict is computed with every unconfirmed attempt at $0 and at its worst case, and kept "
        "only if both agree, else INCONCLUSIVE."),
        "",
        f"| endpoint | F* (baseline) | D_F* [{pct} CI] | R_F* [{pct} CI] | verdict |",
        "|---|---|---|---|---|",
    ]  # fmt: skip
    for ep in ("chat", "code"):
        e = rep["endpoints"][ep]
        c = _primary_vs_f_star(e)
        role = " (primary)" if ep == pr["primary_endpoint"] else ""
        w = e.get("worst_case_estimate")
        tag = ", billed, unconfirmed at $0" if w is not None else ""
        out.append(f"| {ep}{role}{tag} | {lab[e['f_star']]} | {_with_ci(c['d'], c['d_ci'])} | "
                   f"{_ratio_ci(c['r'], c['r_ci'])} | **{e['outcome']}** |")  # fmt: skip
        if w is not None:
            cw = _primary_vs_f_star({**w, "primary": e["primary"]})
            out.append(f"| {ep}{role}, unconfirmed at worst case (estimate) | {lab[w['f_star']]} | "
                       f"{_with_ci(cw['d'], cw['d_ci'])} | {_ratio_ci(cw['r'], cw['r_ci'])} | "
                       f"{w['outcome']} (this scenario) |")  # fmt: skip
    out += ["", (f"**Overall verdict: {rep['overall']}** (chat is primary; code can only block a "
            "pass by failing)."), ""]  # fmt: skip
    ob = rep.get("overall_by_scenario") or {}
    if len(set(ob.values())) > 1:
        out += [(f"- overall by cost scenario: unconfirmed at $0 {ob.get(ZERO)}; at worst case "
                 f"(estimate) {ob.get(WORST)}; they differ, so INCONCLUSIVE (D14).")]  # fmt: skip
    for ep in ("chat", "code"):
        note = rep["endpoints"][ep]["outcome_note"]
        if note:
            out += [f"- {ep}: {note}."]
    out += ["", "## Savings statement", "", rep["statement"], ""]

    for ep in ("chat", "code"):
        e = rep["endpoints"][ep]
        grade = "blind judge, (s - 1) / 9" if ep == "chat" else "hidden tests, pass@1"
        w = e.get("worst_case_estimate")
        basis = ("Costs billed, USD; unconfirmed attempts at $0." if w is not None
                 else "Costs billed, USD.")  # fmt: skip
        out += [f"## {ep.capitalize()} results (n = {e['n']})", "",
                (f"q in [0, 1] ({grade}); every q is a real grade (pending items refuse the "
                 f"report, D10(c), D15(c)). {basis}"), ""]  # fmt: skip
        out += _result_tables(e["rows"], pr["fixed_order"], lab, pct, "billed")
        if w is not None:
            out += ["", (f"Worst-case scenario ({w['label']}); its verdict {w['outcome']}. Costs in "
                    "this table are an estimate where an attempt is unconfirmed:"), ""]  # fmt: skip
            out += _result_tables(w["rows"], pr["fixed_order"], lab, pct, "estimate")
        m = e["mde"]
        out += ["", (f"MDE at this run's size (n = {m['n']}; MDE = {m['factor']} x SD_d / sqrt(n), "
                f"80% power, one-sided 0.05; equal-quality margin delta = {m['delta']}):"), ""]  # fmt: skip
        for a in m["assumed"]:
            ok = "<=" if a["mde"] <= m["delta"] else ">"
            out.append(f"- pre-registered assumption {a['assumption']}: MDE {a['mde']:.3f} "
                       f"({ok} delta)")  # fmt: skip
        if m["measured_e_vs_f_star"] is None:
            out.append("- measured SD_d (E - F*): not measurable with n < 2")
        else:
            ms = m["measured_e_vs_f_star"]
            out.append(f"- measured SD_d (E - F*) {ms['sd_d']:.3f}: MDE {ms['mde']:.3f}")
        out.append("")

    k = rep["counts"]
    t = rep["run_totals"]
    ua, uj = k["unconfirmed"]["answer"], k["unconfirmed"]["judge"]
    codes = ", ".join(f"{c} {n}" for c, n in k["hard_stop_codes"].items()) or "none"
    out += ["## Calls and costs", "",
            (f"- attempts {k['attempts']} (answers {k['answer_attempts']}, judge "
            f"{k['judge_attempts']}); retries {k['retries']}; unconfirmed timeouts "
            f"{k['timeouts_unconfirmed']}; HTTP errors {k['http_errors']}; refusals (D9(a), graded "
            f"as empty answers) {k['refusals']}; stopped at max_tokens (kept as is) "
            f"{k['stopped_at_limit']}, of which without text {k['stopped_at_limit_without_text']}; "
            f"hard-stopped calls {k['hard_stopped']}."),
            (f"- hard stops by code: {codes}; of which 4xx {k['hard_stops_4xx']}. Rule: "
            f"{rep['hard_stop_rule']}."),
            (f"- unconfirmed attempts (D14): answers {ua['attempts']}, judge {uj['attempts']}; "
            f"scenario zero counts them at $0; scenario worst case at answers "
            f"{_usd(ua[WORST]['usd_estimate'])}, judge {_usd(uj[WORST]['usd_estimate'])} "
            "(estimate, worst case of attempts whose billing is unconfirmed)."),
            (f"- content-policy drops (D16): {k['dropped_items']} item(s), "
            f"{k['policy_refusals']} policy-refusal record(s); billed for dropped items (in no "
            f"system's cost) {_usd(k['dropped_billed_usd'])}."),
            (f"- judge replies that did not parse (D15(d), every round, never scored q = 0), per "
            f"system: {_unparsed(k, lab)}."),
            "- pending requests or grades: 0 (the report refuses while any is pending).",
            (f"- billed in this split: answers {_usd(k['answers_billed_usd'])}, judge (grading, in "
            f"no system's cost) {_usd(k['judge_billed_usd'])}."),
            (f"- whole run, billed (spending guard): {_usd(t['billed_usd'])} of the "
            f"{_usd(t['max_usd'])} cap."),
            f"- held at worst case: {_usd(t['held_usd_estimate'])} ({t['held_label']}).",
            ""]  # fmt: skip
    if rep.get("dropped"):
        out += ["## Items dropped for every system (D16)", "",
                "| item id | endpoint | system | role | status | HTTP status |",
                "|---|---|---|---|---|---|"]
        for d in rep["dropped"]:
            out.append(f"| {d['item_id']} | {d['endpoint']} | {lab.get(d['system'], d['system'])} "
                       f"| {d['role']} | {d['status']} | {d['http_status']} |")  # fmt: skip
        out.append("")
    out += ["## Prices (official pages, with the date read)", "",
            "| what | in $/Mtok | out $/Mtok | checked | source |", "|---|---|---|---|---|"]
    for pr_ in rep["prices"]:
        out.append(f"| {pr_['what']} | {pr_.get('price_in_per_mtok', '-')} | "
                   f"{pr_.get('price_out_per_mtok', '-')} | {pr_['checked']} | {pr_['source']} |")
    out += ["", "## Deviations from the protocol (section 11)", ""]
    out += [f"- {d['id']}, {d['date']}: {d['title']}" for d in rep["deviations"]] or ["- none"]
    out += ["", "## Known limits", ""]
    out += [f"- {x}" for x in rep["known_limits"]]
    if rep["notes"]:
        out += ["", "## Notes", ""] + [f"- {x}" for x in rep["notes"]]
    d = rep["data"]
    code = d["code"]
    out += ["", "## Data", "",
            f"- chat: {d['chat']['attribution']}.",
            (f"- code: {code['dataset'] or 'not chosen yet'}: {code['attribution']}, revision "
            f"{code['revision']}, licence {code['licence']}."),
            ("- This report holds item ids and sha256 hashes only (per-item rows in the JSON file); "
            "no prompt or answer text."), ""]  # fmt: skip
    return "\n".join(out)


def _unparsed(k: Mapping[str, Any], lab: Mapping[str, str]) -> str:
    u = k.get("judge_unparsed") or {}
    return "; ".join(f"{lab.get(m, m)} {n}" for m, n in u.items()) or "none (no chat answer)"


def _result_tables(rows: Sequence[Mapping[str, Any]], fixed: Sequence[str], lab: Mapping[str, str],
                   pct: str, kind: str) -> list[str]:  # fmt: skip
    """The results and D/R tables of one cost scenario; `kind` "billed" or "estimate" (the
    worst-case scenario, where unconfirmed attempts count at their worst case)."""
    out = [(f"| system | n | mean q | {kind} total | {kind} per item | retries "
            "| unconfirmed attempts |"),
           "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        out.append(f"| {r['label']} | {r['n']} | {_f(r['mean_q'])} | "
                   f"{_usd(r['billed_total_usd'])} | {_usd(r['billed_per_item_usd'])} | "
                   f"{r['retries']} | {r['timeouts_unconfirmed']} |")  # fmt: skip
    out += ["", (f"D_F = mean(q_system - q_F) and R_F = sum(c_system) / sum(c_F), each "
            f"with its {pct} CI:"), "",
            "| system | " + " | ".join(f"D vs {lab[f]} | R vs {lab[f]}" for f in fixed) + " |",
            "|---|" + "---|---|" * len(fixed)]  # fmt: skip
    for r in rows:
        cells = []
        for f in fixed:
            c = r["vs"][f]
            cells += [_with_ci(c["d"], c["d_ci"]), _ratio_ci(c["r"], c["r_ci"])]
        out.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    return out


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def write_report(
    rep: Mapping[str, Any], out_dir: str | Path, stem: str, reports_root: str | Path
) -> tuple[Path, Path]:
    """Write <stem>.md and <stem>.json. A dry-run report is refused under `reports_root` (the
    committed reports/ directory) and its file names carry DRY-RUN."""
    out_dir = Path(out_dir)
    if rep["dry_run"]:
        if _inside(out_dir, Path(reports_root)):
            raise ReportError("a dry-run report never goes under reports/ (it is not a result)")
        if "DRY-RUN" not in stem:
            stem = f"{stem}-DRY-RUN"
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = out_dir / f"{stem}.md", out_dir / f"{stem}.json"
    md.write_text(render_markdown(rep), encoding="utf-8", newline="\n")
    js.write_text(json.dumps(_jsonable(rep), indent=1, sort_keys=True) + "\n", encoding="utf-8",
                  newline="\n")  # fmt: skip
    return md, js


def _jsonable(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x



# ---------------------------------------------------------------- from a run's records


def read_records(path: str | Path) -> tuple[list[CallRecord], list[ScoreRecord]]:
    """CallRecords and ScoreRecords from a run's records.jsonl (read only)."""
    calls, scores = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                if "grader" in d:
                    scores.append(ScoreRecord.from_dict(d))
                else:
                    calls.append(CallRecord.from_dict(d))
    return calls, scores


def replay_items(items: Sequence[Any], manifest: Mapping) -> list[Any]:
    """ecoroute.m2.replay.ReplayItem for each harness WorkItem (text in memory only), with the
    manifest's language."""
    index = rp.manifest_index(manifest)
    return [rp.ReplayItem(it.item_id, it.split, it.endpoint, it.text,
                          index[it.item_id]["language"]) for it in items]  # fmt: skip


def router_rows(
    cfg: Mapping, calls: Sequence[CallRecord], scores: Sequence[ScoreRecord],
    items: Sequence[Any], manifest: Mapping, eco: Any, params: Mapping, split: str,
    guard: Mapping[str, Any] | None = None,
) -> dict[str, list[Any]]:  # fmt: skip
    """Offline replay ($0, no call) of the unchanged router (eco's own decision) and of the fixed
    router (`params` from the tuner) on `items`, over the saved outcomes of the three models
    (cost scenario zero; the report prices each choice in both scenarios itself). The items
    dropped under D16 are left out. A pending request or grade raises ReportError."""
    models = list(cfg["models"])
    split_calls = [c for c in calls if c.split == split]
    try:
        outcomes = rp.saved_outcomes(split_calls, [s for s in scores if s.split == split], models,
                                     manifest, scenario=ZERO, guard=guard)  # fmt: skip
    except rp.ReplayError as err:
        raise ReportError(str(err)) from None
    its = [it for it in replay_items(items, manifest) if it.item_id not in outcomes.dropped]
    preds = rp.predict(eco, its, models)
    return {
        UNCHANGED_ROUTER: rp.replay_unchanged(its, preds, outcomes),
        FIXED_ROUTER: rp.replay_fixed(eco.router, params, its, preds, outcomes, models),
    }


def report_from_run(
    cfg: dict, records_path: str | Path, items: Sequence[Any], manifest: Mapping, eco: Any,
    params: Mapping, *, split: str, run_id: str, protocol_path: str | Path, dry_run: bool = False,
    guard_summary: Mapping[str, Any] | None = None, judge_prices: Mapping[str, Any] | None = None,
    notes: Sequence[str] = (),
    guard_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """build_report from a finished stage: its records, the router replays and the metadata.
    `guard_state`: the spending guard's state file contents (optional; see build_report)."""
    calls, scores = read_records(records_path)
    guard = {"flags": (guard_summary or {}).get("flags") or [],
             "entries": (guard_state or {}).get("entries") or {}}  # fmt: skip
    routers = router_rows(cfg, calls, scores, items, manifest, eco, params, split, guard)
    return build_report(cfg, calls, scores, routers, split=split, run_id=run_id,
                        protocol_path=protocol_path, dry_run=dry_run, guard_summary=guard_summary,
                        judge_prices=judge_prices, notes=notes,
                        guard_state=guard_state)  # fmt: skip


def read_guard_state(path: str | Path) -> dict[str, Any]:
    """The spending guard's state file (read only): its per-attempt entries give the billed
    amount of every settled attempt, e.g. a 200-with-error settled from the generation lookup."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- dry run (fake, $0)


def _h(text: str, salt: str) -> float:
    return int(hashlib.sha256((salt + text).encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


class DryRunEco:
    """Dry-run stand-in for the frozen router: the real decision code (Router.decide, clearance
    first) on the catalog entries of the three models, with fixed synthetic predictions instead
    of artifacts/router.pt (which needs the encoder and may be absent). Never used for a result."""

    def __init__(self, cfg: Mapping):
        from ecoroute.routing import Router, tuned_profiles

        u = cfg["systems"]["unchanged_router"]
        self.models = list(cfg["models"])
        self.router = Router(list(cfg["_catalog_entries"].values()),
                             profiles=tuned_profiles({u["profile"]: float(u["tau"])}),
                             policy=u["profile"])  # fmt: skip

    def predictions(self, prompt: str) -> dict[str, float]:
        base = 0.80 + 0.12 * _h(prompt, "dry-run")
        return {m: min(0.99, base + 0.03 * i) for i, m in enumerate(self.models)}

    def route(self, prompt: str, models: Sequence[str] | None = None,
              models_reason: str | None = None, **_: Any):  # fmt: skip
        return self.router.decide(prompt, self.predictions(prompt), models=models,
                                  models_reason=models_reason)  # fmt: skip


def dry_run_tuning_items() -> list[Any]:
    """Synthetic tuning items (3 chat, 2 code; no dataset text) for the dry run's tuner."""
    from ecoroute.m2.harness import WorkItem, sha256_text

    out = []
    for i in range(3):
        t = f"Dry run tuning {i}: reply with one word."
        out.append(WorkItem(f"dry-run/tune-chat-{i}", "tuning", "chat", t, sha256_text(t), i))
    for i in range(2):
        t = ("Dry run tuning: write add(a, b) returning the sum.\nYour code should pass this "
             f"test:\nassert add({i}, 2) == {i + 2}")  # fmt: skip
        out.append(WorkItem(f"dry-run/tune-code-{i}", "tuning", "code", t, sha256_text(t), i,
                            {"test": f"assert add({i}, 2) == {i + 2}", "test_imports": []}))
    return out


def dry_run_manifest(items: Sequence[Any]) -> dict:
    """A manifest (ids, sha256, split, rank, language; no text) for the dry-run items only."""
    eps: dict[str, dict] = {}
    for it in items:
        row = {"id": it.item_id, "sha256": it.sha256, "split": it.split, "rank": it.rank}
        if it.endpoint == "chat":
            row["language"] = "en"
        eps.setdefault(it.endpoint, {"items": []})["items"].append(row)
    return {"manifest_version": 1, "dry_run": True, "endpoints": eps}


def dry_run_tune(cfg: Mapping, manifest: Mapping, eco: DryRunEco, records_path: str | Path,
                 items: Sequence[Any]) -> dict:  # fmt: skip
    """The real tuner (ecoroute.m2.replay.tune, tuning ids only) on the dry run's tuning records
    (unconfirmed attempts at their worst case, D14)."""
    calls, scores = read_records(records_path)
    models = list(cfg["models"])
    outcomes = rp.saved_outcomes(calls, scores, models, manifest, scenario=rp.WORST_CASE)
    its = replay_items(items, manifest)
    return rp.tune(cfg, manifest, eco.router, its, rp.predict(eco, its, models), outcomes)
