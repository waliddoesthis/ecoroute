"""Milestone 2 billed-cost accounting and the hard spending guard (docs/m2-protocol.md, 5 and 7).

Cost of a response = what the provider billed:
- Anthropic: ``usage.input_tokens``, ``output_tokens``, ``cache_read_input_tokens`` and
  ``cache_creation_input_tokens`` (split by ``cache_creation.ephemeral_5m/1h_input_tokens``),
  priced with the catalog (configs/models.yaml) through ecoroute.routing.pricing, as billed
  counts (never rescaled by a tokenizer ratio). The Haiku 5.5 tier above 100,000 input tokens
  applies as the catalog defines it.
- OpenRouter: ``usage.cost`` ("The total amount charged to your account") and ``cost_details``,
  https://openrouter.ai/docs/cookbook/administration/usage-accounting (checked 2026-12-30).
  When a catalog entry is given, the token counts are priced too and compared with usage.cost.
Every BilledCost keeps the raw usage fields (numbers only: no text can ride along).
- Anthropic thinking is billed inside ``usage.output_tokens``;
  ``output_tokens_details.thinking_tokens`` ("the part of that total that went to thinking",
  build-with-claude/thinking/pricing, read 2026-12-31) is kept as Usage.reasoning_tokens.
- Anthropic refusals (D9(a)) are priced per REFUSAL_PRICING_SOURCE (see anthropic_cost).
- A ``usage.service_tier`` other than "standard" or a ``usage.inference_geo`` other than
  "global" leaves the cost unconfirmed (D9(e)): the catalog prices are standard, global prices.
  A null or missing field counts as "other than" (TIER_GEO_SOURCE): the docs give null no
  meaning and do not say that a missing field means standard or global.

The OpenRouter credit purchase fee (5.5% on card, $0.80 minimum, https://openrouter.ai/docs/faq
read 2026-12-30) is never part of a per-request cost. The guard counts it as a separate overhead
(an estimate: the fee is charged on credit purchases, not on requests) against the cap.

SpendGuard(max_usd) is the hard limit. Before every attempt (each retry is a new attempt) the
caller reserves the attempt's worst case. A reservation that would pass the cap only because of
other reservations still in flight waits for them to settle; the guard stops (SpendStop) only
when spent + held + this worst case + fee overhead would pass the cap, so the caller can save
its results. After the response the reservation settles to the billed cost. A timeout stays held
at its worst case until reconcile() confirms the billed cost. Nothing here ever receives a
provider key or prompt text; a state file lets a resumed run continue from what was already
spent, its cap can only be lowered, never raised, and it keeps the preflight record (D11).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_HALF_EVEN, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from ecoroute.m2.schema import USAGE_SOURCES, Usage
from ecoroute.routing.pricing import request_cost, tokens_per_estimate

log = logging.getLogger(__name__)

STATE_VERSION = 1
# https://openrouter.ai/docs/faq, read 2026-12-30: "On PayGo Standard, OpenRouter charges a 5.5%
# ($0.80 minimum) fee on card credit purchases"; "purchasing $5 in credits ... charges $5.80".
OPENROUTER_CARD_FEE_RATE = 0.055
OPENROUTER_CARD_FEE_MIN_USD = 0.80
FEE_SOURCE = "https://openrouter.ai/docs/faq (read 2026-12-30)"
# https://openrouter.ai/pricing, read 2026-12-30: "An attempt that errors is not charged for its
# model tokens ... auxiliary services ... may still be billed" (elisions as recorded in
# .agent/PLAN.md, follow-up F8). settle_error() settles an OpenRouter error to $0 only because M2
# sends no plugin, web search or other auxiliary service: ecoroute.m2.clients checks every request
# body before it is sent (check_no_auxiliary) and refuses one that asks for any.
OPENROUTER_ERROR_SOURCE = "https://openrouter.ai/pricing (read 2026-12-30)"
CHARS_PER_TOKEN = 4  # the estimate basis of ecoroute.routing.pricing (characters / 4)

# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/pricing, read
# 2026-12-30 and re-read 2026-12-31, table "Rates":
#   "Partway through the response, in any category | Yes: the input, and the output up to the
#    refusal"
#   "Before any output, in `bio`, `frontier_llm`, or `reasoning_extraction` | Yes"
#   "Before any output, in `cyber`, `cryptanalysis`, or `general_harms` | No"
#   "Before any output, with a `null` category | No"
#   "The billed categories can change."
# "How usage is counted": "A refusal reports its tokens in `usage` whether or not it's billed,
# and no field says which applies. Work it out from `stop_details.category` and from whether the
# model produced output." Before any output = an empty `content` ("Before any output | Empty",
# build-with-claude/refusals-and-fallback/reference/responses, read 2026-12-31).
REFUSAL_PRICING_SOURCE = (
    "https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/pricing "
    "(read 2026-12-30, re-read 2026-12-31)"
)
REFUSAL_NOT_BILLED_BEFORE_OUTPUT = frozenset({"cyber", "cryptanalysis", "general_harms", None})
REFUSAL_BILLED_BEFORE_OUTPUT = frozenset({"bio", "frontier_llm", "reasoning_extraction"})
# "max_tokens covers thinking and text together, and Claude doesn't write past it"
# (build-with-claude/thinking/reference/configuration, "Output limit", read 2026-12-31).
THINKING_LIMIT_BASIS = (
    "thinking inside max_tokens (platform.claude.com build-with-claude/thinking/reference/"
    "configuration, Output limit, read 2026-12-31)"
)
# https://openrouter.ai/docs/api/reference/parameters, "Max Tokens", read 2026-12-31: "For
# reasoning models, this limit covers reasoning tokens and visible output together on most
# providers." A provider that bills reasoning beyond max_tokens shows up as
# billed_above_worst_case, flagged by the guard.
OPENROUTER_REASONING_LIMIT_BASIS = (
    "reasoning inside max_tokens on most providers (openrouter.ai/docs/api/reference/"
    "parameters, Max Tokens, read 2026-12-31)"
)
_SHORT_CODE = re.compile(r"^[a-z0-9_]{1,40}$")
# https://platform.claude.com/docs/en/api/messages, read 2026-12-31, response `usage`:
#   "`inference_geo: string or null` The geographic region where inference was performed for
#    this request."
#   "`service_tier: "standard" or "priority" or "batch" or null` If the request used the
#    priority, standard, or batch tier."
# Neither field is marked optional and no meaning is given to null. The request's
# `inference_geo` says "If not specified, the workspace's `default_inference_geo` is used", and
# that default can be a geo other than global. So a null or missing field proves neither
# "standard" nor "global": the cost is unconfirmed, held at its worst case, the guard stops.
TIER_GEO_SOURCE = "https://platform.claude.com/docs/en/api/messages (usage, read 2026-12-31)"
TIER_GEO_FLAGS = frozenset({
    "service_tier_not_standard", "service_tier_null", "service_tier_missing",
    "inference_geo_not_global", "inference_geo_null", "inference_geo_missing",
})  # fmt: skip

_Q = Decimal("1e-12")  # accounting unit: 1e-12 USD
_CALL_ID = re.compile(r"^[A-Za-z0-9_.:/=-]{1,200}$")
_PROVIDERS = ("anthropic", "openrouter")
_STOP_REASON = re.compile(r"^[A-Za-z0-9_ .:=$/-]{1,200}$")


class SpendCapError(ValueError):
    """The spending cap is missing or invalid, or the state file does not allow it."""


class SpendStop(RuntimeError):
    """The guard refuses to send: the cap would be crossed, or a cost could not be confirmed.

    Carries the guard's summary so the caller can save its results and report what was spent.
    """

    def __init__(self, reason: str, summary: dict):
        super().__init__(reason)
        self.reason = reason
        self.summary = summary


# ---------------------------------------------------------------- money helpers


def _dec(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a number")
    try:
        d = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not d.is_finite():
        raise ValueError(f"{name} must be finite")
    return d


def _up(d: Decimal) -> Decimal:
    return d.quantize(_Q, rounding=ROUND_CEILING)


def _near(d: Decimal) -> Decimal:
    return d.quantize(_Q, rounding=ROUND_HALF_EVEN)


def validate_max_usd(value: Any) -> Decimal:
    """The cap as a Decimal. None, a bool, a non-number, NaN, infinity or <= 0 is refused:
    there is no default that allows spending."""
    if value is None:
        raise SpendCapError("max_usd is required: give the spending cap in USD explicitly")
    if isinstance(value, str):
        value = value.strip()
    try:
        d = _dec(value, "max_usd")
    except ValueError:
        raise SpendCapError(f"max_usd must be a finite number > 0, got {value!r}") from None
    if d <= 0:
        raise SpendCapError(f"max_usd must be > 0, got {value!r}")
    return d


def openrouter_purchase_fee(credits_usd: float, rate: float = OPENROUTER_CARD_FEE_RATE,
                            min_usd: float = OPENROUTER_CARD_FEE_MIN_USD) -> float:  # fmt: skip
    """Card fee of one OpenRouter credit purchase (an overhead, not a request cost)."""
    if credits_usd <= 0:
        return 0.0
    return max(min_usd, rate * credits_usd)


# ---------------------------------------------------------------- billed cost


def _raw_numbers(obj: Any) -> Any:
    """A copy of a usage mapping keeping only numbers, booleans and None (nested mappings
    and lists too). Strings are dropped, so no text from a response can be stored."""
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            kept = _raw_numbers(v)
            if kept is not _DROP and isinstance(k, str) and re.fullmatch(r"[A-Za-z0-9_]{1,64}", k):
                out[k] = kept
        return out
    if isinstance(obj, (list, tuple)):
        return [x for x in (_raw_numbers(v) for v in obj) if x is not _DROP]
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else _DROP
    return _DROP


_DROP = object()


def _count(usage: Mapping, key: str) -> int | None:
    v = usage.get(key)
    if v is None:
        return 0
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        return None
    return v


@dataclass(frozen=True)
class BilledCost:
    """Cost of one response from the usage the provider billed.

    usd is None when the billed cost cannot be known (missing or invalid usage): the guard then
    keeps the attempt at its worst case and flags it. Never an estimate otherwise.
    """

    provider: str
    usd: float | None
    raw_usage: dict
    usage: Usage | None
    usage_source: str
    provider_cost_usd: float | None = None  # OpenRouter usage.cost
    computed_usd: float | None = None  # OpenRouter: token counts x catalog prices (cross-check)
    flags: tuple[str, ...] = ()
    basis: tuple[str, ...] = ()

    @property
    def confirmed(self) -> bool:
        return self.usd is not None


def _tier_geo_flags(usage: Mapping) -> list[str]:
    """D9(e): a service tier other than "standard" or an inference geo other than "global" is
    not priced by the catalog (standard, global prices). A null or missing field is not
    "standard" or "global" either (TIER_GEO_SOURCE), so it is flagged the same way."""
    flags = []
    for key, want, name in (("service_tier", "standard", "service_tier_not_standard"),
                            ("inference_geo", "global", "inference_geo_not_global")):  # fmt: skip
        if key not in usage:
            flags.append(f"{key}_missing")
        elif usage[key] is None:
            flags.append(f"{key}_null")
        elif usage[key] != want:
            flags.append(name)
    return flags


def _refusal_billing(category: Any, output_blocks: Any) -> tuple[bool, list[str], str]:
    """(billed, flags, basis) of one Anthropic refusal, per REFUSAL_PRICING_SOURCE."""
    if category is not None and not isinstance(category, str):
        category = "?"  # not a documented shape: an unrecognised category
    known = category in REFUSAL_NOT_BILLED_BEFORE_OUTPUT or category in REFUSAL_BILLED_BEFORE_OUTPUT
    flags = [] if known else ["refusal_category_unknown"]
    name = "null" if category is None else category if known else "an unrecognised category"
    if isinstance(output_blocks, bool) or not isinstance(output_blocks, int) or output_blocks < 0:
        # Whether output came first is not known: billed (the upper bound), flagged.
        flags += ["refusal_output_unknown", "refusal_billed"]
        return True, flags, f"refusal ({name}), output before it not known: billed as usage x price"
    if output_blocks == 0 and category in REFUSAL_NOT_BILLED_BEFORE_OUTPUT:
        flags.append("refusal_not_billed")
        return False, flags, (f"refusal before any output, category {name}: not billed, "
                              f"per {REFUSAL_PRICING_SOURCE}")  # fmt: skip
    flags.append("refusal_billed")
    when = "before any output" if output_blocks == 0 else "partway through the response"
    return True, flags, (f"refusal {when}, category {name}: billed as usage x price, "
                         f"per {REFUSAL_PRICING_SOURCE}")  # fmt: skip


def anthropic_cost(
    entry: Mapping[str, Any],
    usage: Any,
    *,
    stop_reason: str | None = None,
    refusal_category: str | None = None,
    output_blocks: int | None = None,
) -> BilledCost:
    """Billed cost of one Anthropic response, from its ``usage`` and catalog entry ``entry``.

    ``output_tokens_details.thinking_tokens`` goes to Usage.reasoning_tokens (it is already
    inside output_tokens, so the price does not change). With ``stop_reason="refusal"``, give
    ``refusal_category`` (``stop_details.category``; None for a null category) and
    ``output_blocks`` (the number of ``content`` blocks: 0 = before any output). A refusal
    before any output in cyber, cryptanalysis, general_harms or a null category costs $0; any
    other refusal is billed at usage x price, and an unrecognised category is flagged
    (REFUSAL_PRICING_SOURCE). A service tier other than standard or an inference geo other than
    global, null or missing included (TIER_GEO_SOURCE), gives usd None (unconfirmed, flagged):
    the guard then holds it and stops."""
    src = USAGE_SOURCES["anthropic"]
    if not isinstance(usage, Mapping):
        return BilledCost("anthropic", None, {}, None, src, flags=("missing_usage",))
    raw = _raw_numbers(usage)
    if "input_tokens" not in usage or "output_tokens" not in usage:
        return BilledCost("anthropic", None, raw, None, src, flags=("missing_usage",))
    keys = ("input_tokens", "output_tokens", "cache_read_input_tokens",
            "cache_creation_input_tokens")  # fmt: skip
    n = {k: _count(usage, k) for k in keys}
    if None in n.values():
        return BilledCost("anthropic", None, raw, None, src, flags=("invalid_usage",))
    flags = []
    od = usage.get("output_tokens_details")
    thinking = _count(od, "thinking_tokens") if isinstance(od, Mapping) else 0
    if thinking is None or thinking > n["output_tokens"]:
        flags.append("invalid_thinking_tokens")  # kept out of the record; the price is unchanged
        thinking = 0
    total_w = n["cache_creation_input_tokens"]
    cc = usage.get("cache_creation")
    w5 = _count(cc, "ephemeral_5m_input_tokens") if isinstance(cc, Mapping) else None
    w1 = _count(cc, "ephemeral_1h_input_tokens") if isinstance(cc, Mapping) else None
    if w5 is None or w1 is None:
        # No TTL breakdown: price every cache write at the dearer 1-hour price (an upper bound).
        w5, w1 = 0, total_w
        if total_w:
            flags.append("cache_ttl_unknown_priced_1h")
    elif w5 + w1 != total_w:
        flags.append("cache_creation_mismatch")
        w1 = max(w1, total_w - w5)
    server = usage.get("server_tool_use")
    if isinstance(server, Mapping) and any(
        isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in server.values()
    ):
        # Server tools (e.g. web search) are billed per use; this module has no price for them.
        return BilledCost("anthropic", None, raw, None, src, flags=("unpriced_server_tools",))

    inp, out, read = n["input_tokens"], n["output_tokens"], n["cache_read_input_tokens"]
    writes = w5 + w1
    rec = Usage(input_tokens=inp, output_tokens=out, cache_read_input_tokens=read,
                cache_creation_5m_input_tokens=w5, cache_creation_1h_input_tokens=w1,
                reasoning_tokens=thinking)  # fmt: skip
    unpriced = _tier_geo_flags(usage)
    if unpriced:
        # D9(e): the usage is recorded, but the catalog does not price this tier or geo.
        return BilledCost("anthropic", None, raw, rec, src, flags=tuple(flags + unpriced))
    c5 = request_cost(entry, inp, read, writes, out, "5m")
    write_usd = 0.0
    if writes:
        c1 = request_cost(entry, inp, read, writes, out, "1h")
        write_usd = (c5.cache_write_usd * w5 + c1.cache_write_usd * w1) / writes
    usd = c5.input_usd + c5.cache_read_usd + write_usd + c5.output_usd
    if c5.estimated:
        flags.append("catalog_price_fallback")
    basis = tuple(c5.basis)
    if stop_reason == "refusal":
        billed, rflags, rbasis = _refusal_billing(refusal_category, output_blocks)
        flags += rflags
        basis += (rbasis,)
        if not billed:
            usd = 0.0
    return BilledCost("anthropic", usd, raw, rec, src, flags=tuple(flags), basis=basis)


def openrouter_cost(
    usage: Any, entry: Mapping[str, Any] | None = None, tolerance: float = 0.01
) -> BilledCost:
    """Billed cost of one OpenRouter response: ``usage.cost``. With a catalog entry for the
    served model, the token counts are priced too; a relative difference above `tolerance`
    is flagged (cost_mismatch). A missing or invalid usage.cost gives usd None (flagged)."""
    src = USAGE_SOURCES["openrouter"]
    if not isinstance(usage, Mapping):
        return BilledCost("openrouter", None, {}, None, src, flags=("missing_usage",))
    raw = _raw_numbers(usage)
    flags = []
    cost = usage.get("cost")
    ok_cost = (isinstance(cost, (int, float)) and not isinstance(cost, bool)
               and math.isfinite(cost) and cost >= 0)  # fmt: skip
    if not ok_cost:
        flags.append("missing_usage_cost")
    if usage.get("is_byok") is True:
        flags.append("byok")

    rec = None
    computed = None
    pt, ct = _count(usage, "prompt_tokens"), _count(usage, "completion_tokens")
    if "prompt_tokens" in usage and "completion_tokens" in usage and None not in (pt, ct):
        pd = usage.get("prompt_tokens_details")
        cd = usage.get("completion_tokens_details")
        cached = (_count(pd, "cached_tokens") if isinstance(pd, Mapping) else 0) or 0
        written = (_count(pd, "cache_write_tokens") if isinstance(pd, Mapping) else 0) or 0
        reasoning = (_count(cd, "reasoning_tokens") if isinstance(cd, Mapping) else 0) or 0
        uncached = max(0, pt - cached - written)
        rec = Usage(input_tokens=uncached, output_tokens=ct, cache_read_input_tokens=cached,
                    cache_creation_5m_input_tokens=written, reasoning_tokens=reasoning)  # fmt: skip
        if entry is not None:
            # completion_tokens includes reasoning tokens, billed at the output rate.
            computed = request_cost(entry, uncached, cached, written, ct, "5m").usd
            if ok_cost and abs(computed - cost) > max(1e-9, tolerance * max(computed, cost)):
                flags.append("cost_mismatch")
    else:
        flags.append("missing_token_counts")
    usd = float(cost) if ok_cost else None
    return BilledCost("openrouter", usd, raw, rec, src, provider_cost_usd=usd,
                      computed_usd=computed, flags=tuple(flags),
                      basis=("OpenRouter usage.cost (credits = USD)",))  # fmt: skip


def usage_cost(
    provider: str, usage: Any, entry: Mapping[str, Any] | None = None, **refusal: Any
) -> BilledCost:
    """Billed cost of one response from `provider` ("anthropic" needs the catalog entry).
    `refusal` (stop_reason, refusal_category, output_blocks) goes to anthropic_cost; OpenRouter's
    usage.cost is already what was billed, refusal or not, so it is not used there."""
    if provider == "anthropic":
        if entry is None:
            raise ValueError("anthropic_cost needs the model's catalog entry")
        return anthropic_cost(entry, usage, **refusal)
    if provider == "openrouter":
        return openrouter_cost(usage, entry)
    raise ValueError(f"provider must be one of {_PROVIDERS}")


# ---------------------------------------------------------------- worst case (estimates)


def estimate_tokens(text: str) -> int:
    """Estimated tokens of `text` on the pricing basis (characters / 4, rounded up). Only the
    length is used; the text is not kept."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def worst_input_tokens(ratio: float | None, tokens: int, estimated: bool = True) -> int:
    """Input tokens for the worst case: an estimate is scaled by the tokenizer ratio (1.3 for
    the 5.x Claude models) and rounded up; a counted value (estimated=False) is kept."""
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError("tokens must be a non-negative integer")
    if not estimated or ratio is None:
        return tokens
    return math.ceil(tokens * float(ratio) - 1e-9)


@dataclass(frozen=True)
class WorstCase:
    """The most one attempt can cost: an estimate (rule 1), with its basis."""

    usd: float
    input_tokens: int
    output_tokens: int
    basis: str

    def label(self) -> str:
        return f"${self.usd:.6f} (estimate, worst case; {self.basis})"


def anthropic_worst_case(
    entry: Mapping[str, Any], input_tokens: int, max_tokens: int, estimated: bool = True
) -> WorstCase:
    """Worst case of one Claude attempt: every input token uncached plus max_tokens output, at
    the price tier the input reaches. No cache_control in M2. Adaptive thinking (the models'
    default, D8) is billed as output and stays inside max_tokens (THINKING_LIMIT_BASIS), so
    max_tokens at the output price covers it."""
    inp = worst_input_tokens(tokens_per_estimate(entry), input_tokens, estimated)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
        raise ValueError("max_tokens must be a non-negative integer")
    c = request_cost(entry, inp, 0, 0, max_tokens)
    how = "input estimated x tokenizer ratio, rounded up" if estimated else "input counted"
    basis = (f"{inp} input + {max_tokens} max output tokens, {THINKING_LIMIT_BASIS}, {how}; "
             f"{'; '.join(c.basis)}")  # fmt: skip
    return WorstCase(c.usd, inp, max_tokens, basis)


def openrouter_worst_case(
    prices: Mapping[str, Any],
    input_tokens: int,
    max_tokens: int,
    *,
    reasoning_max_tokens: int,
    estimated: bool = True,
) -> WorstCase:
    """Worst case of one OpenRouter attempt (judge or Auto). `prices` has price_in_per_mtok,
    price_out_per_mtok, optionally price_reasoning_per_mtok (default: the output price) and
    tokens_per_estimate. reasoning_max_tokens (required) is added on top of max_tokens at the
    reasoning rate (the judge's bound, D7(c)). Auto passes 0: its reasoning is inside max_tokens
    (OPENROUTER_REASONING_LIMIT_BASIS), and the basis says so."""
    for name, v in (("max_tokens", max_tokens), ("reasoning_max_tokens", reasoning_max_tokens)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    ratio = tokens_per_estimate(prices)
    inp = worst_input_tokens(ratio, input_tokens, estimated)
    if not estimated:
        how = "input counted"
    elif ratio is None:
        # The judge's prices carry no tokenizer ratio: the estimate is used as it is (F7).
        how = "input estimated, tokenizer ratio unknown, x1.0"
    else:
        how = f"input estimated x tokenizer ratio {ratio:g}, rounded up"
    p_in = float(prices["price_in_per_mtok"])
    p_out = float(prices["price_out_per_mtok"])
    p_reason = float(prices.get("price_reasoning_per_mtok", p_out))
    usd = (inp * p_in + max_tokens * p_out + reasoning_max_tokens * p_reason) / 1e6
    within = "" if reasoning_max_tokens else f" ({OPENROUTER_REASONING_LIMIT_BASIS})"
    basis = (f"{inp} input + {max_tokens} max output + {reasoning_max_tokens} reasoning tokens"
             f"{within} at {p_in:g}/{p_out:g}/{p_reason:g} $/Mtok"
             f" ({prices.get('name', 'given prices')}, checked {prices.get('prices_checked', '?')})"
             f"; {how}; card fee counted separately by the guard")  # fmt: skip
    return WorstCase(usd, inp, max_tokens + reasoning_max_tokens, basis)


def max_prices(entries: list[Mapping[str, Any]]) -> dict:
    """Upper-bound prices over several models (OpenRouter Auto over its allowed models): the
    highest input and output price and tokenizer ratio, each taken separately."""
    if not entries:
        raise ValueError("max_prices needs at least one entry")
    ratios = [tokens_per_estimate(e) or 1.0 for e in entries]
    checked = sorted(str(e.get("prices_checked", "?")) for e in entries)
    return {
        "name": "max over " + ", ".join(str(e.get("name", "?")) for e in entries),
        "price_in_per_mtok": max(float(e["price_in_per_mtok"]) for e in entries),
        "price_out_per_mtok": max(float(e["price_out_per_mtok"]) for e in entries),
        "tokens_per_estimate": max(ratios),
        "prices_checked": checked[0],
    }


# ---------------------------------------------------------------- spending guard


@dataclass(frozen=True)
class Reservation:
    call_id: str
    provider: str
    role: str
    worst_case_usd: float


@dataclass
class _Entry:
    provider: str
    role: str
    worst: Decimal
    status: str  # reserved | held | settled
    billed: Decimal | None = None
    flags: list[str] = field(default_factory=list)

    @property
    def counted(self) -> Decimal:
        return self.billed if self.status == "settled" else self.worst

    def to_json(self) -> dict:
        return {"provider": self.provider, "role": self.role, "worst": str(self.worst),
                "status": self.status, "billed": None if self.billed is None else str(self.billed),
                "flags": list(self.flags)}  # fmt: skip


_STATUSES = ("reserved", "held", "settled")


def _entry_from_json(cid: Any, e: Any) -> _Entry:
    """One state-file entry, validated (F6): a known status, provider and role, a worst case > 0,
    a billed amount >= 0 exactly when settled, and short flag codes. Anything else raises
    SpendCapError, so a hand-edited or corrupt state file cannot lower what was spent."""
    if not isinstance(cid, str) or not _CALL_ID.match(cid) or not isinstance(e, Mapping):
        raise SpendCapError("guard state: bad entry")
    if e.get("status") not in _STATUSES:
        raise SpendCapError(f"guard state: entry {cid} has an unknown status")
    if e.get("provider") not in _PROVIDERS:
        raise SpendCapError(f"guard state: entry {cid} has an unknown provider")
    if e.get("role") not in ("answer", "judge"):
        raise SpendCapError(f"guard state: entry {cid} has an unknown role")
    try:
        worst = _dec(e["worst"], "worst")
        billed = None if e.get("billed") is None else _dec(e["billed"], "billed")
    except (KeyError, ValueError):
        raise SpendCapError(f"guard state: entry {cid} has an invalid amount") from None
    if worst <= 0:
        raise SpendCapError(f"guard state: entry {cid} has a worst case <= 0")
    if billed is not None and billed < 0:
        raise SpendCapError(f"guard state: entry {cid} has a negative billed amount")
    if (billed is None) != (e["status"] != "settled"):
        raise SpendCapError(f"guard state: entry {cid}: billed is set exactly when settled")
    flags = e.get("flags", [])
    if not isinstance(flags, list) or not all(
        isinstance(f, str) and re.fullmatch(r"[a-z0-9_]{1,40}", f) for f in flags
    ):
        raise SpendCapError(f"guard state: entry {cid} has invalid flags")
    return _Entry(e["provider"], e["role"], worst, e["status"], billed, list(flags))


_HASH_NAME = re.compile(r"^[a-z0-9_.-]{1,64}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PROBE_NAME = re.compile(r"^[A-Za-z0-9_.:/-]{1,100}$")
_PROBE_INTS = ("input_tokens", "output_tokens", "thinking_tokens")
_PROBE_FIELDS = (*_PROBE_INTS, "cost_usd", "served_model")
_PREFLIGHT_FIELDS = ("key", "date", "probes", "invalidated")


def _nonneg_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def validate_preflight(rec: Any) -> dict:
    """A preflight record (D11), checked and copied; anything else raises SpendCapError:
    - key: {name: sha256 hex} (protocol, config, catalog entries, probe bodies, ...), non-empty;
    - date: an ISO date (YYYY-MM-DD);
    - probes: {probe name: {input_tokens, output_tokens, thinking_tokens: int >= 0,
      cost_usd: number >= 0, served_model: model id or None}}, non-empty;
    - invalidated: None, or the short code of the hard stop that invalidated it.
    No other field is accepted, so no text (prompt, answer, message) can be stored."""
    if not isinstance(rec, Mapping) or set(rec) - set(_PREFLIGHT_FIELDS):
        raise SpendCapError("preflight record: not a mapping of key, date, probes, invalidated")
    key, date, probes = rec.get("key"), rec.get("date"), rec.get("probes")
    if not isinstance(key, Mapping) or not key or not all(
        isinstance(k, str) and _HASH_NAME.match(k) and isinstance(v, str) and _SHA256.match(v)
        for k, v in key.items()
    ):
        raise SpendCapError("preflight record: key must map names to sha256 hex digests")
    try:
        if not isinstance(date, str) or len(date) != 10:
            raise ValueError
        dt.date.fromisoformat(date)
    except ValueError:
        raise SpendCapError("preflight record: date must be YYYY-MM-DD") from None
    if not isinstance(probes, Mapping) or not probes:
        raise SpendCapError("preflight record: probes must be a non-empty mapping")
    out_probes = {}
    for name, p in probes.items():
        if not isinstance(name, str) or not _PROBE_NAME.match(name) or not isinstance(p, Mapping):
            raise SpendCapError("preflight record: bad probe")
        if set(p) - set(_PROBE_FIELDS) or not all(_nonneg_int(p.get(k)) for k in _PROBE_INTS):
            raise SpendCapError(f"preflight record: probe {name} needs token counts >= 0 only")
        cost = p.get("cost_usd")
        if (isinstance(cost, bool) or not isinstance(cost, (int, float))
                or not math.isfinite(cost) or cost < 0):  # fmt: skip
            raise SpendCapError(f"preflight record: probe {name} needs cost_usd >= 0")
        served = p.get("served_model")
        if served is not None and not (isinstance(served, str) and _PROBE_NAME.match(served)):
            raise SpendCapError(f"preflight record: probe {name} has a bad served_model")
        out_probes[name] = {**{k: p[k] for k in _PROBE_INTS}, "cost_usd": cost,
                            "served_model": served}  # fmt: skip
    inv = rec.get("invalidated")
    if inv is not None and not (isinstance(inv, str) and _SHORT_CODE.match(inv)):
        raise SpendCapError("preflight record: invalidated must be None or a short code")
    return {"key": dict(key), "date": date, "probes": out_probes, "invalidated": inv}


class SpendGuard:
    """Hard spending cap over every call of a run (answers, judge, OpenRouter Auto).

    Thread-safe (one lock and its condition variable, no await inside), so threads and asyncio
    tasks can share one guard. committed = settled billed costs + held and reserved worst cases
    + the OpenRouter card fee overhead on the OpenRouter part, and never passes max_usd.

    A reservation that does not fit only because of reservations in flight (reserved by
    another thread that is not itself waiting) waits on the condition variable until one of
    them leaves the reserved state; it stops (SpendStop) when settled + held + this worst case
    (+ fee) would pass the cap, or when nothing that could still settle is in flight (no
    deadlock: an asyncio task never waits for a reservation of its own event-loop thread).
    """

    def __init__(
        self,
        max_usd: Any,
        state_path: str | Path | None = None,
        *,
        openrouter_fee_rate: float = OPENROUTER_CARD_FEE_RATE,
        openrouter_fee_min_usd: float = OPENROUTER_CARD_FEE_MIN_USD,
    ):
        cap = validate_max_usd(max_usd)
        self._fee_rate = _dec(openrouter_fee_rate, "openrouter_fee_rate")
        self._fee_min = _dec(openrouter_fee_min_usd, "openrouter_fee_min_usd")
        if self._fee_rate < 0 or self._fee_min < 0:
            raise SpendCapError("OpenRouter fee rate and minimum must be >= 0")
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._entries: dict[str, _Entry] = {}
        self._flags: list[dict] = []
        self._stopped: str | None = None
        self._preflight: dict | None = None
        # Owners are per-thread token objects, never thread ids: an OS reuses the id of a
        # thread that has ended (Linux does), and a reservation outlives the thread that made it.
        self._tls = threading.local()
        self._inflight: dict[str, object] = {}  # reserved call id -> token of its thread
        self._waiting: dict[object, int] = {}  # thread token -> reservations it waits to make
        self._res_other = Decimal(0)  # reserved (in flight) worst cases, not OpenRouter
        self._res_openrouter = Decimal(0)
        self._path = Path(state_path) if state_path is not None else None
        self.cap = cap
        if self._path is not None and self._path.exists():
            self._load(cap)
        self._other = sum((e.counted for e in self._entries.values()
                           if e.provider != "openrouter"), Decimal(0))  # fmt: skip
        self._openrouter = sum((e.counted for e in self._entries.values()
                                if e.provider == "openrouter"), Decimal(0))  # fmt: skip
        self.peak_committed_usd = float(self._committed(self._other, self._openrouter))
        if self._path is not None:
            self._save()

    # -------------------------------------------------- state file
    def _load(self, cap: Decimal) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if data.get("version") != STATE_VERSION:
                raise SpendCapError(f"{self._path}: unknown state version")
            file_cap = validate_max_usd(data["max_usd"])
            rate = _dec(data["openrouter_fee_rate"], "fee rate")
            fee_min = _dec(data["openrouter_fee_min_usd"], "fee min")
            entries = {cid: _entry_from_json(cid, e) for cid, e in data["entries"].items()}
            flags = list(data.get("flags", []))
            pre = data.get("preflight")
            preflight = None if pre is None else validate_preflight(pre)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
            if isinstance(err, SpendCapError):
                raise
            raise SpendCapError(f"{self._path}: unreadable guard state ({type(err).__name__})")
        if cap > file_cap:
            raise SpendCapError(
                f"max_usd {cap} is above the cap {file_cap} recorded in {self._path}: a resumed "
                "run cannot raise its cap"
            )
        if rate != self._fee_rate or fee_min != self._fee_min:
            raise SpendCapError(f"{self._path}: the OpenRouter fee settings differ from the run's")
        for cid, e in entries.items():
            if e.status == "reserved":
                # Sent (or about to be) when the last process ended: outcome unknown.
                e.status = "held"
                e.flags.append("in_flight_at_resume")
                flags.append({"call_id": cid, "flag": "in_flight_at_resume"})
        self._entries, self._flags, self._preflight = entries, flags, preflight

    def _save(self) -> None:
        if self._path is None:
            return
        data = {
            "version": STATE_VERSION,
            "max_usd": str(self.cap),
            "openrouter_fee_rate": str(self._fee_rate),
            "openrouter_fee_min_usd": str(self._fee_min),
            "entries": {cid: e.to_json() for cid, e in self._entries.items()},
            "flags": self._flags,
            "preflight": self._preflight,
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(self._path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self._path)

    # -------------------------------------------------- accounting
    def _fee(self, openrouter: Decimal) -> Decimal:
        if openrouter <= 0:
            return Decimal(0)
        return _up(max(self._fee_min, self._fee_rate * openrouter))

    def _committed(self, other: Decimal, openrouter: Decimal) -> Decimal:
        return other + openrouter + self._fee(openrouter)

    def _add(self, provider: str, amount: Decimal) -> None:
        if provider == "openrouter":
            self._openrouter += amount
        else:
            self._other += amount
        committed = float(self._committed(self._other, self._openrouter))
        self.peak_committed_usd = max(self.peak_committed_usd, committed)

    def _flag(self, call_id: str, flag: str) -> None:
        self._flags.append({"call_id": call_id, "flag": flag})
        self._entries[call_id].flags.append(flag)

    def _summary(self) -> dict:
        by = {"reserved": Decimal(0), "held": Decimal(0), "settled": Decimal(0)}
        roles: dict[str, Decimal] = {}
        for e in self._entries.values():
            by[e.status] += e.counted
            roles[e.role] = roles.get(e.role, Decimal(0)) + e.counted
        fee = self._fee(self._openrouter)
        committed = self._committed(self._other, self._openrouter)
        return {
            "max_usd": float(self.cap),
            "spent_usd": float(by["settled"]),  # billed, confirmed
            "held_usd": float(by["held"]),  # timeouts etc., at worst case until reconciled
            "reserved_usd": float(by["reserved"]),  # in flight, at worst case
            "openrouter_usd": float(self._openrouter),
            "openrouter_fee_overhead_usd": float(fee),
            "openrouter_fee_overhead_label": (
                f"estimate: card fee {self._fee_rate * 100:g}% (min ${self._fee_min}) on the "
                f"OpenRouter credits this run needs, per {FEE_SOURCE}; not in per-request costs"
            ),
            "committed_usd": float(committed),
            "remaining_usd": float(self.cap - committed),
            "by_role_usd": {k: float(v) for k, v in sorted(roles.items())},
            "attempts": len(self._entries),
            "flags": list(self._flags),
            "stopped": self._stopped,
        }

    def summary(self) -> dict:
        with self._lock:
            return self._summary()

    @property
    def stopped(self) -> str | None:
        return self._stopped

    @property
    def waiting(self) -> int:
        """Reservations now waiting for reservations in flight to settle."""
        with self._lock:
            return sum(self._waiting.values())

    def status_of(self, call_id: str) -> str | None:
        """reserved, held or settled for a call id this guard (or its state file) knows, else
        None. A resumed run uses it so an attempt already reserved is never sent or billed again."""
        with self._lock:
            e = self._entries.get(call_id)
            return None if e is None else e.status

    def _stop(self, reason: str) -> SpendStop:
        if self._stopped is None:
            self._stopped = reason
            log.warning("spending guard stopped: %s", reason)
        self._cond.notify_all()  # every waiting reservation stops too
        return SpendStop(reason, self._summary())

    def _leave_reserved(self, cid: str, e: _Entry) -> None:
        """Call `cid` is no longer in flight (settled, held, errored or cancelled): its
        reservation stops counting as in flight, and waiting reservations look again."""
        if self._inflight.pop(cid, None) is not None:
            if e.provider == "openrouter":
                self._res_openrouter -= e.worst
            else:
                self._res_other -= e.worst
        self._cond.notify_all()

    def _owner(self) -> object:
        """This thread's owner token: a fresh object per thread, kept alive by the guard while a
        reservation or a wait refers to it, so it is never equal to another thread's token."""
        token = getattr(self._tls, "token", None)
        if token is None:
            token = self._tls.token = object()
        return token

    def _live_inflight(self, me: object) -> bool:
        """True if some reservation in flight belongs to a thread that is neither this one nor
        waiting itself, so it can still settle and free room."""
        return any(t is not me and t not in self._waiting for t in self._inflight.values())

    def _entry(self, res: Reservation | str, want: str) -> tuple[str, _Entry]:
        cid = res.call_id if isinstance(res, Reservation) else res
        e = self._entries.get(cid)
        if e is None:
            raise KeyError(f"no reservation {cid!r}")
        if e.status != want:
            raise ValueError(f"call {cid!r} is {e.status}, expected {want}")
        return cid, e

    # -------------------------------------------------- public API
    def reserve(
        self, call_id: str, worst_case_usd: float | WorstCase, *, provider: str,
        role: str = "answer",
    ) -> Reservation:  # fmt: skip
        """Reserve one attempt's worst case before sending it. If it fits only once reservations
        in flight have settled, wait for them (condition variable, no polling). Raises SpendStop
        (and stops the guard for every worker) if settled + held + this worst case would cross
        the cap, if nothing in flight could still free room, or if the guard is stopped."""
        if not isinstance(call_id, str) or not _CALL_ID.match(call_id):
            raise ValueError("call_id must be 1-200 characters of [A-Za-z0-9_.:/=-]")
        if provider not in _PROVIDERS:
            raise ValueError(f"provider must be one of {_PROVIDERS}")
        if role not in ("answer", "judge"):
            raise ValueError("role must be answer or judge")
        usd = worst_case_usd.usd if isinstance(worst_case_usd, WorstCase) else worst_case_usd
        worst = _up(_dec(usd, "worst_case_usd"))
        if worst <= 0:
            raise ValueError("worst_case_usd must be > 0")
        me = self._owner()
        add_or = worst if provider == "openrouter" else Decimal(0)
        add_other = worst - add_or
        with self._cond:
            while True:
                if self._stopped is not None:
                    raise SpendStop(self._stopped, self._summary())
                if call_id in self._entries:
                    raise ValueError(
                        f"call_id {call_id!r} was already reserved (a retry needs its own id)")
                after = self._committed(self._other + add_other, self._openrouter + add_or)
                if after <= self.cap:
                    break
                # Without the reservations in flight: settled + held + this worst case (+ fee).
                floor = self._committed(self._other - self._res_other + add_other,
                                        self._openrouter - self._res_openrouter + add_or)
                if floor > self.cap:
                    raise self._stop(
                        f"cap reached: reserving ${worst} for {call_id} would commit ${floor} "
                        f"of max_usd ${self.cap} with settled and held costs alone"
                    )
                if not self._live_inflight(me):
                    raise self._stop(
                        f"cap reached: reserving ${worst} for {call_id} would commit ${after} "
                        f"of max_usd ${self.cap}, and no reservation in flight can free room"
                    )
                self._waiting[me] = self._waiting.get(me, 0) + 1
                try:
                    self._cond.wait()  # woken by every settle, hold, error, cancel or stop
                finally:
                    self._waiting[me] -= 1
                    if not self._waiting[me]:
                        del self._waiting[me]
            self._entries[call_id] = _Entry(provider, role, worst, "reserved")
            self._inflight[call_id] = me
            self._res_other += add_other
            self._res_openrouter += add_or
            self._add(provider, worst)
            self._save()
            return Reservation(call_id, provider, role, float(worst))

    def settle(self, res: Reservation | str, billed: BilledCost | float) -> float:
        """Settle a reserved attempt to its billed cost. A BilledCost without a confirmed cost
        (missing usage, OpenRouter usage.cost missing) stays held at the worst case, is
        flagged, and stops the guard. Returns the amount now counted for the attempt."""
        with self._lock:
            cid, e = self._entry(res, "reserved")
            if isinstance(billed, BilledCost) and not billed.confirmed:
                self._leave_reserved(cid, e)
                e.status = "held"
                for f in billed.flags or ("unconfirmed_cost",):
                    self._flag(cid, f)
                self._flag(cid, "held_at_worst_case")
                self._save()
                self._stop(f"billed cost of {cid} unknown ({', '.join(billed.flags)}); "
                           "held at worst case")  # fmt: skip
                return float(e.worst)
            usd = billed.usd if isinstance(billed, BilledCost) else billed
            amount = self._amount(usd)  # a bad amount raises and leaves the attempt reserved
            self._leave_reserved(cid, e)
            return self._confirm(cid, e, amount)

    @staticmethod
    def _amount(usd: Any) -> Decimal:
        amount = _near(_dec(usd, "billed_usd"))
        if amount < 0:
            raise ValueError("billed_usd must be >= 0")
        return amount

    def _confirm(self, cid: str, e: _Entry, usd: Any) -> float:
        amount = self._amount(usd)
        e.status, e.billed = "settled", amount
        self._add(e.provider, amount - e.worst)
        if amount > e.worst:
            self._flag(cid, "billed_above_worst_case")
            if self._committed(self._other, self._openrouter) > self.cap:
                self._stop(f"billed cost of {cid} was above its worst case and crossed the cap")
        self._save()
        return float(amount)

    def hold(self, res: Reservation | str, reason: str = "timeout") -> float:
        """The attempt's outcome is unknown (timeout, connection lost): it stays counted at its
        worst case until reconcile() confirms the billed cost."""
        if not re.fullmatch(r"[a-z0-9_]{1,40}", reason):
            raise ValueError("reason must be a short code like timeout")
        with self._lock:
            cid, e = self._entry(res, "reserved")
            self._leave_reserved(cid, e)
            e.status = "held"
            self._flag(cid, reason)
            self._save()
            return float(e.worst)

    def reconcile(self, call_id: str, billed: BilledCost | float) -> float:
        """Confirm the billed cost of a held attempt (e.g. read later from the provider).
        A confirmed 0 is allowed; an unconfirmed BilledCost leaves it held."""
        with self._lock:
            cid, e = self._entry(call_id, "held")
            if isinstance(billed, BilledCost):
                if not billed.confirmed:
                    raise ValueError(f"cannot reconcile {cid}: billed cost still unknown")
                billed = billed.usd
            self._flag(cid, "reconciled")
            return self._confirm(cid, e, billed)

    def settle_error(self, res: Reservation | str, http_status: int) -> float:
        """The provider answered with an HTTP error. OpenRouter: "An attempt that errors is not
        charged" (OPENROUTER_ERROR_SOURCE), so it settles to 0, flagged. Anthropic: no such
        statement was checked, so the attempt stays held at its worst case until reconciled."""
        if isinstance(http_status, bool) or not isinstance(http_status, int):
            raise TypeError("http_status must be an integer")
        with self._lock:
            cid, e = self._entry(res, "reserved")
            self._leave_reserved(cid, e)
            self._flag(cid, f"http_{http_status}")
            if e.provider == "openrouter" and http_status >= 400:
                self._flag(cid, "error_not_charged")
                return self._confirm(cid, e, 0)
            e.status = "held"
            self._flag(cid, "held_at_worst_case")
            self._save()
            return float(e.worst)

    def stop(self, reason: str) -> str:
        """Stop the guard for every worker (a hard stop, D10(d): no new attempt anywhere). Every
        reservation waiting now wakes and raises SpendStop, and every later reserve() raises
        SpendStop, so none of them returns a reservation. The first reason is kept and returned.
        Like every guard stop it is not written to the state file: a resumed run finds the
        hard stop in its records and stops again before any call. Call it before settling or
        cancelling the attempt that caused the stop, so the room that frees is never used.
        `reason` is a short code or phrase ([A-Za-z0-9_ .:=$/-], at most 200 characters), never
        a prompt, answer or message text."""
        if not isinstance(reason, str) or not _STOP_REASON.match(reason):
            raise ValueError("reason must be 1-200 characters of [A-Za-z0-9_ .:=$/-]")
        with self._lock:
            self._stop(reason)
            return self._stopped

    def cancel(self, res: Reservation | str) -> None:
        """Release a reservation whose request was never sent (only while still reserved)."""
        with self._lock:
            cid, e = self._entry(res, "reserved")
            self._leave_reserved(cid, e)
            del self._entries[cid]
            self._add(e.provider, -e.worst)
            self._flags.append({"call_id": cid, "flag": "cancelled_unsent"})
            self._save()

    # -------------------------------------------------- preflight record (D11)
    def record_preflight(self, record: Mapping[str, Any]) -> dict:
        """Record a passing preflight (validate_preflight; `invalidated` must be absent or None)
        in the guard state, replacing any earlier one. Returns the stored copy."""
        rec = validate_preflight(record)
        if rec["invalidated"] is not None:
            raise SpendCapError("record_preflight records a pass: invalidated must be None")
        with self._lock:
            self._preflight = rec
            self._save()
            return json.loads(json.dumps(rec))

    def preflight(self) -> dict | None:
        """A copy of the preflight record (None if there is none)."""
        with self._lock:
            return None if self._preflight is None else json.loads(json.dumps(self._preflight))

    def invalidate_preflight(self, code: str) -> bool:
        """Invalidate the preflight pass (a hard stop, D10(d)) with a short code, saved at once.
        The first code is kept. Returns False if there is no preflight record."""
        if not isinstance(code, str) or not _SHORT_CODE.match(code):
            raise ValueError("code must be a short code like http_400")
        with self._lock:
            if self._preflight is None:
                return False
            if self._preflight["invalidated"] is None:
                self._preflight["invalidated"] = code
                self._save()
            return True

    def preflight_passed(self, key: Mapping[str, str]) -> bool:
        """True only for a recorded, not invalidated preflight whose key equals `key`."""
        with self._lock:
            p = self._preflight
            return p is not None and p["invalidated"] is None and p["key"] == dict(key)
