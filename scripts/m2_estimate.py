"""Milestone 2 cost estimates, from the code's own estimators ($0: no key, no network).

    python scripts/m2_estimate.py

Builds every stage on the real items (the committed manifests and the local text cache under
data/m2/cache) with clients whose transport refuses every request, and prints what each stage
would print before its first call: the preflight plan (ecoroute.m2.preflight.plan) and, for the
pilot 10+3, tuning 60+20 and the test sizes 100+30, 200+60 and 400+100 with and without tuning,
Harness.plan: the estimate low / central / high (thinking assumption of D8(g), API-added input
included), the worst case the spending guard reserves, the largest single reservation and a
workable cap. The OpenRouter card fee (5.5%, $0.80 minimum) is counted as the guard counts it,
once per guard state. Every figure is an estimate, labelled with its basis; nothing is measured.

Only for this estimate: the OpenRouter Auto slugs, still unconfirmed in configs/m2.yaml, are
replaced by placeholders (they do not change any price: Auto is priced as the dearest allowed
model) and the run-day Auto shape flag is set while a Harness is built, then restored. No
request can be sent: no key is read and every transport raises before any network use. Nothing
is written outside a temporary directory, which is removed at the end.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import httpx

from ecoroute.m2 import harness as hs
from ecoroute.m2 import preflight as pf
from ecoroute.m2 import schema as m2_schema
from ecoroute.m2.billing import (
    FEE_SOURCE,
    OPENROUTER_CARD_FEE_MIN_USD,
    SpendGuard,
    openrouter_purchase_fee,
)
from ecoroute.m2.clients import AnthropicClient, OpenRouterClient
from ecoroute.m2.datasets import load_manifests
from ecoroute.m2.schema import load_config

NO_KEY = "estimate-only-no-key"  # not a key: every transport refuses before any request
WORKERS = 4  # scripts/m2_run.py --workers default
LEVELS = hs.ESTIMATE_THINKING_LEVELS
MAIN_SIZES = ("100", "200", "400")


class NoRequest(RuntimeError):
    """Raised by the estimate's transport: no request is ever sent."""


def _refuse(request: httpx.Request) -> httpx.Response:
    raise NoRequest("estimate only: no request is sent")


@contextlib.contextmanager
def _estimate_only_auto_shape() -> Iterator[None]:
    """Lets a pilot or main Harness be built for its plan only (it is never run): the run-day
    Auto shape flag is set for the construction and restored afterwards."""
    saved = m2_schema.AUTO_SHAPE_CHECKED
    m2_schema.AUTO_SHAPE_CHECKED = saved or "estimate only (no request can be sent)"
    try:
        yield
    finally:
        m2_schema.AUTO_SHAPE_CHECKED = saved


def estimate_config(cfg: dict) -> dict:
    """The loaded config with placeholder Auto slugs (prices unchanged) for the plan only."""
    return hs.dry_run_config(cfg)


def stage_plan(cfg: dict, stage: str, items: list, tmp: Path) -> dict:
    """Harness.plan of `stage` on `items`, in a fresh guard state under `tmp` (never run)."""
    fee_rate = float(cfg["systems"]["openrouter_auto"]["card_fee"])
    guard = SpendGuard(1e6, tmp / f"{stage}-state.json", openrouter_fee_rate=fee_rate)
    timeout = float(cfg["calls"]["timeout_s"])
    t = httpx.MockTransport(_refuse)
    with _estimate_only_auto_shape():
        h = hs.Harness(cfg, stage, items, guard, tmp / stage, workers=WORKERS,
                       anthropic=AnthropicClient(NO_KEY, timeout_s=timeout, transport=t),
                       openrouter=OpenRouterClient(NO_KEY, timeout_s=timeout, transport=t),
                       printer=lambda _s: None)  # fmt: skip
    try:
        return h.plan()
    finally:
        h.close()


def preflight_plan(cfg: dict) -> dict:
    """preflight.plan of the five probes, plus its OpenRouter part without the fee (for one
    guard state shared with the stage it opens)."""
    probes = pf.build_probes(cfg)
    rate = float(cfg["systems"]["openrouter_auto"]["card_fee"])
    p = dict(pf.plan(probes, rate, OPENROUTER_CARD_FEE_MIN_USD))
    p["no_fee_usd"] = pf.plan(probes, 0.0, 0.0)["estimate_usd"]
    p["no_fee_worst_usd"] = pf.plan(probes, 0.0, 0.0)["worst_usd"]
    orp = [q for q in probes if q.provider == "openrouter"]
    p["openrouter_usd"] = pf.plan(orp, 0.0, 0.0)["estimate_usd"]
    p["openrouter_worst_usd"] = pf.plan(orp, 0.0, 0.0)["worst_usd"]
    return p


def _fee(usd: float, cfg: dict) -> float:
    rate = float(cfg["systems"]["openrouter_auto"]["card_fee"])
    return openrouter_purchase_fee(usd, rate, OPENROUTER_CARD_FEE_MIN_USD)


def with_preflight(p: dict, pre: dict, cfg: dict) -> dict:
    """A stage and its own preflight in one guard state: the card fee counted once on the
    state's OpenRouter total, as the guard counts it."""
    out = {}
    keys = {"low": "estimate_low_usd", "central": "estimate_usd", "high": "estimate_high_usd"}
    for lv in LEVELS:
        o_stage = p["estimate_openrouter_usd"][lv]
        no_fee = p[keys[lv]] - _fee(o_stage, cfg) + pre["no_fee_usd"]
        out[lv] = no_fee + _fee(o_stage + pre["openrouter_usd"], cfg)
    o_w = p["worst_openrouter_usd"]
    out["worst"] = (p["worst_usd"] - _fee(o_w, cfg) + pre["no_fee_worst_usd"]
                    + _fee(o_w + pre["openrouter_worst_usd"], cfg))  # fmt: skip
    out["largest"] = max(p["largest_reservation_usd"], pre["largest_reservation_usd"])
    rate = float(cfg["systems"]["openrouter_auto"]["card_fee"])
    out["allow"] = in_flight_allowance(p["largest_call_usd"], rate)
    return out


def in_flight_allowance(largest_call: float, fee_rate: float) -> float:
    """Estimate: WORKERS reservations in flight at once, each at the largest single worst case
    (card fee rate on top; the $0.80 minimum is already in the stage's estimate)."""
    return WORKERS * largest_call * (1 + fee_rate)


def workable_cap(high: float, allowance: float) -> float:
    """Estimate: a cap that lets a stage finish if every call bills its high estimate, with
    WORKERS reservations in flight at their worst case at once."""
    return high + allowance


def price_lines(cfg: dict, today: dt.date) -> list[str]:
    limit = int(cfg["max_price_age_days"])
    out = []
    rows = [(n, cfg["_catalog_entries"][n]) for n in cfg["models"]] + [
        (hs.JUDGE_PRICES["name"] + " (judge)", hs.JUDGE_PRICES)]
    for name, e in rows:
        checked = dt.date.fromisoformat(str(e["prices_checked"]))
        age = (today - checked).days
        flag = (f"OLDER THAN {limit} DAYS: re-read before any paid call" if age > limit
                else f"within the {limit}-day limit")  # fmt: skip
        ratio = e.get("tokens_per_estimate") or "unknown (x1.0)"
        out.append(f"  prices used by the estimate: {name}: ${float(e['price_in_per_mtok']):g} in"
                   f" / ${float(e['price_out_per_mtok']):g} out per Mtok, tokenizer ratio "
                   f"{ratio}; {e['price_source']}, checked {checked} ({age} days, {flag})")
    rate = float(cfg["systems"]["openrouter_auto"]["card_fee"])
    out.append(f"  card fee used by the estimate: {rate * 100:g}%, "
               f"${OPENROUTER_CARD_FEE_MIN_USD:.2f} minimum per guard state ({FEE_SOURCE})")
    return out


def _row(label: str, c: dict) -> str:
    return (f"  {label}: estimate ${c['low']:.2f} / ${c['central']:.2f} / ${c['high']:.2f} (low"
            f" / central / high); worst case reserved (estimate) ${c['worst']:.2f}; largest "
            f"single reservation (estimate, card fee included) ${c['largest']:.2f}; workable cap"
            f" (estimate, high + {WORKERS} in flight) ${workable_cap(c['high'], c['allow']):.2f}")


def _as_row(p: dict, cfg: dict) -> dict:
    rate = float(cfg["systems"]["openrouter_auto"]["card_fee"])
    return {"low": p["estimate_low_usd"], "central": p["estimate_usd"],
            "high": p["estimate_high_usd"], "worst": p["worst_usd"],
            "largest": p["largest_reservation_usd"],
            "allow": in_flight_allowance(p["largest_call_usd"], rate)}  # fmt: skip


def _sum(*rows: dict) -> dict:
    return {k: (max(r[k] for r in rows) if k in ("largest", "allow") else sum(r[k] for r in rows))
            for k in ("low", "central", "high", "worst", "largest", "allow")}


def main(argv: list[str] | None = None, say: Callable[[str], None] = print,
         today: dt.date | None = None) -> int:  # fmt: skip
    today = today or dt.date.today()
    base = load_config(ROOT / "configs" / "m2.yaml")
    cfg = estimate_config(base)
    manifest = load_manifests(base, ROOT)
    cache = ROOT / base["paths"]["cache"]

    say("M2 cost estimates (estimate, not measured; from Harness.plan and preflight.plan; "
        "no request sent)")  # fmt: skip
    for line in price_lines(base, today):
        say(line)
    say(f"  estimate basis: {hs.ESTIMATE_BASIS}")
    say(f"  estimate basis (thinking): {hs.THINKING_BASIS}")
    say(f"  worst-case basis (estimate): {hs.WORST_BASIS}")

    pre = preflight_plan(cfg)
    say("preflight (D11, 5 probes, own guard state):")
    say(f"  preflight: estimate ${pre['estimate_usd']:.4f} ({pre['estimate_basis']}); "
        f"worst case reserved (estimate) ${pre['worst_usd']:.4f}; largest single reservation "
        f"(estimate) ${pre['largest_reservation_usd']:.4f}; smallest workable cap (estimate, "
        f"every probe at its worst case) ${pre['smallest_workable_cap_usd']:.4f}")

    plans: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="m2-estimate-") as d:
        tmp = Path(d)
        plans["pilot"] = stage_plan(cfg, "pilot", hs.load_items(base, manifest, cache, "pilot"),
                                    tmp)  # fmt: skip
        plans["tune"] = stage_plan(cfg, "tune", hs.load_items(base, manifest, cache, "tune"), tmp)
        for size in MAIN_SIZES:
            items = hs.load_items(base, manifest, cache, "main", size)
            plans[size] = stage_plan(cfg, "main", items, tmp / f"main-{size}")

    sizes = base["split"]["sizes"]
    names = {"pilot": "pilot {chat}+{code}".format(**base["split"]["pilot"]),
             "tune": "tuning {chat}+{code}".format(**base["split"]["tuning"])}
    for s in MAIN_SIZES:
        names[s] = "test {chat}+{code}".format(**sizes[s])
    say("each stage alone (its own guard state, no preflight):")
    for k, p in plans.items():
        say(_row(f"{names[k]} ({p['answer_calls']} answer calls, {p['judge_calls']} judge "
                 "calls)", _as_row(p, cfg)))  # fmt: skip
    say("each stage with its own preflight in the same guard state (card fee counted once):")
    combined = {k: with_preflight(p, pre, cfg) for k, p in plans.items()}
    for k, c in combined.items():
        say(_row(f"preflight + {names[k]}", c))
    say("test sizes with tuning (tuning and test each in their own guard state with their own "
        "preflight, so each pays its own card fee):")  # fmt: skip
    for s in MAIN_SIZES:
        say(_row(f"{names['tune']} + {names[s]}", _sum(combined["tune"], combined[s])))
    say("caveats (estimate): the worst case is reached only if every answer used all of its "
        "max_tokens; each retry reserves its own worst case on top; the guard holds a "
        "reservation only while it is in flight")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
