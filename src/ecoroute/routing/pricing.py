"""Cost of one request from its full token usage.

A request's input has three parts, each with its own price:
- uncached input tokens (``price_in_per_mtok``),
- cache reads (``price_cache_read_per_mtok``),
- cache writes, by cache lifetime (``price_cache_write_5m_per_mtok``,
  ``price_cache_write_1h_per_mtok``),
plus the output tokens (``price_out_per_mtok``). All prices are USD per million tokens.

Price tiers. ``long_context_price`` (one mapping, or a list of them) holds the prices for
prompts over ``above_tokens``. The prompt length counts every input token, cache reads and
cache writes included, and a request over the threshold pays the higher prices on all of
its tokens. This is how the official Anthropic page defines the Claude Haiku 5.5 tier
(https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-29):
"A request's prompt length counts all of its input tokens, including cache reads and
cache writes. Each request is priced on its own: a request over the threshold pays the
higher prices even when part of its prompt is a cache hit".

Older catalog entries have no cache prices. Their cached tokens are priced at the input
price, as before, and the result is flagged as an estimate saying so. The same holds per
tier: a price tier without its own cache prices prices cached tokens at that tier's input
price, and the label names the tier.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

CACHE_TTLS = ("5m", "1h")
# Lifetime of a cache entry, by TTL, from the start of the request that wrote or last read
# it (https://platform.claude.com/docs/en/build-with-claude/prompt-caching, read 2026-12-29).
CACHE_TTL_SECONDS = {"5m": 300.0, "1h": 3600.0}
_WRITE_FIELD = {
    "5m": "price_cache_write_5m_per_mtok",
    "1h": "price_cache_write_1h_per_mtok",
}


@dataclass(frozen=True)
class RequestCost:
    """USD cost of one request, split by token kind, and what it rests on."""

    model: str
    usd: float
    input_usd: float
    cache_read_usd: float
    cache_write_usd: float
    output_usd: float
    prompt_tokens: int
    tier: str  # "standard" or "over N tokens"
    estimated: bool
    basis: tuple[str, ...]  # why it is an estimate, and where its prices come from

    def label(self) -> str:
        """The cost as text, marked as an estimate (with its basis) when it is one."""
        kind = "estimate" if self.estimated else "computed from the given token usage"
        return f"${self.usd:.5f} ({kind}; {'; '.join(self.basis)})"


@dataclass(frozen=True)
class RequestTokens:
    """Input tokens of one request, before it is sent, and how they were counted.

    uncached_in: tokens after the last cache_control breakpoint (or all of them).
    cache_read / cache_write: tokens up to the last breakpoint, read from or written to the
    model's prompt cache. Which one applies needs the model's cache state; without it the
    prefix is given as a cache write (a cold cache), the dearer case.
    method: how the counts were made (for the explanation), e.g. "characters / 4".
    """

    uncached_in: int
    cache_read: int = 0
    cache_write: int = 0
    cache_ttl: str = "5m"
    estimated: bool = True
    method: str = "characters / 4"

    @property
    def total(self) -> int:
        return self.uncached_in + self.cache_read + self.cache_write

    def describe(self) -> str:
        """The counts as text, for the explanation (no prompt text, only numbers)."""
        how = f"estimated as {self.method}" if self.estimated else self.method
        text = f"{self.total:,} input tokens ({how})"
        cached = []
        if self.cache_read:
            cached.append(f"{self.cache_read:,} as cache reads")
        if self.cache_write:
            cached.append(f"{self.cache_write:,} as {self.cache_ttl} cache writes")
        if cached:
            text += ", of which " + " and ".join(cached)
        return text


def _tier(m: Mapping[str, Any], prompt_tokens: int) -> tuple[Mapping[str, Any], str]:
    tiers = m.get("long_context_price") or []
    if isinstance(tiers, Mapping):
        tiers = [tiers]
    over = [t for t in tiers if prompt_tokens > int(t["above_tokens"])]
    if not over:
        return m, "standard"
    t = max(over, key=lambda t: int(t["above_tokens"]))
    return t, f"over {int(t['above_tokens'])} tokens"


def request_cost(
    m: Mapping[str, Any],
    uncached_in: int,
    cache_read: int = 0,
    cache_write: int = 0,
    out: int = 0,
    cache_ttl: str = "5m",
    tokens_estimated: bool = False,
) -> RequestCost:
    """Cost of one request to catalog entry ``m``.

    tokens_estimated says the token counts are an estimate (for example chars/4) rather
    than the usage the provider billed; the result is then labelled an estimate.
    """
    if cache_ttl not in CACHE_TTLS:
        raise ValueError(f"cache_ttl must be one of {CACHE_TTLS}, got {cache_ttl!r}")
    counts = {"uncached_in": uncached_in, "cache_read": cache_read,
              "cache_write": cache_write, "out": out}  # fmt: skip
    for name, n in counts.items():
        if n < 0:
            raise ValueError(f"{name} must be >= 0, got {n}")

    prompt_tokens = uncached_in + cache_read + cache_write
    prices, tier = _tier(m, prompt_tokens)
    name = m.get("name", "?")
    basis = []
    if tokens_estimated:
        basis.append("token counts estimated, not billed usage")

    # A tier without its own input or output price keeps the standard one.
    p_in = float(prices.get("price_in_per_mtok", m.get("price_in_per_mtok", 0.0)))
    p_out = float(prices.get("price_out_per_mtok", m.get("price_out_per_mtok", 0.0)))

    # A missing cache price falls back to the input price of the same tier (never to the
    # standard tier's cache price, which would understate a long prompt), flagged as an
    # estimate that names where the price is missing.
    where = "catalog entry" if tier == "standard" else f"{tier} tier of the catalog entry"

    def cache_price(field: str, tokens: int, what: str) -> float:
        value = prices.get(field)
        if value is not None:
            return float(value)
        if tokens:
            basis.append(
                f"{what} priced at the {tier} tier input price (no {field} in the {where})"
            )
        return p_in

    p_read = cache_price("price_cache_read_per_mtok", cache_read, "cache reads")
    p_write = cache_price(_WRITE_FIELD[cache_ttl], cache_write, f"{cache_ttl} cache writes")
    estimated = bool(basis)
    basis.append(f"catalog prices of {name}, {tier} tier")

    input_usd = uncached_in * p_in / 1e6
    read_usd = cache_read * p_read / 1e6
    write_usd = cache_write * p_write / 1e6
    out_usd = out * p_out / 1e6
    return RequestCost(
        model=name,
        usd=input_usd + read_usd + write_usd + out_usd,
        input_usd=input_usd,
        cache_read_usd=read_usd,
        cache_write_usd=write_usd,
        output_usd=out_usd,
        prompt_tokens=prompt_tokens,
        tier=tier,
        estimated=estimated,
        basis=tuple(basis),
    )
