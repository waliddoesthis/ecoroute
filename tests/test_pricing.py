"""Request cost from full token usage: uncached input, cache reads/writes, output, tiers.

Anthropic test prices were copied from the official pricing pages on 2026-12-29:
https://platform.claude.com/docs/en/about-claude/pricing (model pricing table and
"Long context pricing"), cross-checked with https://claude.com/pricing (redirect target of
https://www.anthropic.com/pricing). USD per million tokens.
"""

from pathlib import Path

import pytest
import yaml

from ecoroute.routing import Router
from ecoroute.routing.pricing import request_cost

CATALOG = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"

OPUS_5_6 = {
    "name": "claude-opus-5-6",
    "price_in_per_mtok": 4.00,
    "price_out_per_mtok": 20.00,
    "price_cache_write_5m_per_mtok": 5.00,
    "price_cache_write_1h_per_mtok": 8.00,
    "price_cache_read_per_mtok": 0.20,
}
HAIKU_4_5 = {
    "name": "claude-haiku-4-5",
    "price_in_per_mtok": 1.00,
    "price_out_per_mtok": 5.00,
    "price_cache_write_5m_per_mtok": 1.25,
    "price_cache_write_1h_per_mtok": 2.00,
    "price_cache_read_per_mtok": 0.10,
}
HAIKU_5_5 = {
    "name": "claude-haiku-5-5",
    "price_in_per_mtok": 0.10,
    "price_out_per_mtok": 0.50,
    "price_cache_write_5m_per_mtok": 0.125,
    "price_cache_write_1h_per_mtok": 0.20,
    "price_cache_read_per_mtok": 0.01,
    # "$0.50 / MTok for prompts over 100,000 tokens" (and the row's other prices).
    "long_context_price": {
        "above_tokens": 100_000,
        "price_in_per_mtok": 0.50,
        "price_out_per_mtok": 2.50,
        "price_cache_write_5m_per_mtok": 0.625,
        "price_cache_write_1h_per_mtok": 1.00,
        "price_cache_read_per_mtok": 0.05,
    },
}


# The four PRODUCT.md prices: next turn's input with 100,000 cached tokens.
def test_warm_opus_5_6_reads_100k_cached_tokens():
    assert request_cost(OPUS_5_6, 0, cache_read=100_000).usd == pytest.approx(0.02)


def test_cold_haiku_4_5_writes_100k_tokens():
    assert request_cost(HAIKU_4_5, 0, cache_write=100_000).usd == pytest.approx(0.125)


def test_cold_haiku_5_5_writes_100k_tokens_at_standard_tier():
    # Exactly 100,000 tokens is not "over 100,000", so the standard prices apply.
    c = request_cost(HAIKU_5_5, 0, cache_write=100_000)
    assert c.tier == "standard"
    assert c.usd == pytest.approx(0.0125)


def test_cold_opus_5_6_writes_100k_tokens():
    assert request_cost(OPUS_5_6, 0, cache_write=100_000).usd == pytest.approx(0.50)


# Haiku 5.5 tier boundary, as the official page defines it.
def test_haiku_5_5_tier_boundary_uncached():
    below = request_cost(HAIKU_5_5, 100_000, out=1_000)
    above = request_cost(HAIKU_5_5, 100_001, out=1_000)
    assert below.tier == "standard"
    assert below.usd == pytest.approx(100_000 * 0.10 / 1e6 + 1_000 * 0.50 / 1e6)
    assert above.tier == "over 100000 tokens"
    # Over the threshold, every token (output too) pays the higher price.
    assert above.usd == pytest.approx(100_001 * 0.50 / 1e6 + 1_000 * 2.50 / 1e6)


def test_haiku_5_5_cached_tokens_count_toward_the_threshold():
    # 99,999 cache reads + 2 new tokens = 100,001 prompt tokens: over the threshold.
    c = request_cost(HAIKU_5_5, 2, cache_read=99_999)
    assert c.prompt_tokens == 100_001
    assert c.usd == pytest.approx(2 * 0.50 / 1e6 + 99_999 * 0.05 / 1e6)
    # 99,999 cache reads + 1 new token = 100,000: standard prices.
    c = request_cost(HAIKU_5_5, 1, cache_read=99_999)
    assert c.usd == pytest.approx(1 * 0.10 / 1e6 + 99_999 * 0.01 / 1e6)


def test_haiku_5_5_cold_next_turn_with_new_tokens_crosses_the_tier():
    # 100,000 cached-to-be tokens plus a 500-token new message: over 100,000, so the whole
    # cache write is billed at $0.625 rather than $0.125 (D2: the official rule).
    c = request_cost(HAIKU_5_5, 500, cache_write=100_000)
    assert c.usd == pytest.approx(500 * 0.50 / 1e6 + 100_000 * 0.625 / 1e6)


def test_one_hour_cache_write_price():
    assert request_cost(OPUS_5_6, 0, cache_write=100_000, cache_ttl="1h").usd == pytest.approx(
        0.80
    )
    with pytest.raises(ValueError):
        request_cost(OPUS_5_6, 0, cache_write=1, cache_ttl="10m")


def test_negative_tokens_rejected():
    with pytest.raises(ValueError):
        request_cost(OPUS_5_6, -1)


def test_breakdown_adds_up():
    c = request_cost(OPUS_5_6, 1_000, cache_read=50_000, cache_write=2_000, out=800)
    assert c.input_usd == pytest.approx(1_000 * 4.00 / 1e6)
    assert c.cache_read_usd == pytest.approx(50_000 * 0.20 / 1e6)
    assert c.cache_write_usd == pytest.approx(2_000 * 5.00 / 1e6)
    assert c.output_usd == pytest.approx(800 * 20.00 / 1e6)
    assert c.usd == pytest.approx(c.input_usd + c.cache_read_usd + c.cache_write_usd + c.output_usd)
    assert not c.estimated


def test_old_entry_without_cache_prices_costs_as_before_and_says_estimate():
    old = {"name": "old", "price_in_per_mtok": 2.0, "price_out_per_mtok": 10.0}
    c = request_cost(old, 1_000, cache_read=3_000, cache_write=4_000, out=500)
    assert c.usd == pytest.approx((8_000 * 2.0 + 500 * 10.0) / 1e6)
    assert c.estimated
    assert "estimate" in c.label()
    assert "input price" in c.label()
    # Without cached tokens nothing is guessed.
    assert not request_cost(old, 1_000, out=500).estimated


def test_estimated_token_counts_are_labelled_with_their_basis():
    c = request_cost(OPUS_5_6, 400, out=100, tokens_estimated=True)
    assert c.estimated
    label = c.label()
    assert label.startswith(f"${c.usd:.5f} (estimate")
    assert "token counts estimated" in label
    assert "catalog prices of claude-opus-5-6" in label


def _catalog_entry(name):
    models = yaml.safe_load(CATALOG.read_text())["models"]
    return next(m for m in models if m["name"] == name)


def test_gemini_long_context_price_is_read_from_the_catalog():
    gem = _catalog_entry("gemini-3.1-pro")
    lc = gem["long_context_price"]
    at = request_cost(gem, lc["above_tokens"], out=1_000)
    over = request_cost(gem, lc["above_tokens"] + 1, out=1_000)
    assert at.tier == "standard"
    assert at.usd == pytest.approx(
        (lc["above_tokens"] * gem["price_in_per_mtok"] + 1_000 * gem["price_out_per_mtok"]) / 1e6
    )
    assert over.usd == pytest.approx(
        ((lc["above_tokens"] + 1) * lc["price_in_per_mtok"] + 1_000 * lc["price_out_per_mtok"])
        / 1e6
    )
    # The router's cost uses the tier as well.
    cost, _wh, _est = Router([gem]).true_cost(gem, lc["above_tokens"] + 1, 1_000)
    assert cost == pytest.approx(over.usd)


def test_router_true_cost_unchanged_for_entries_without_tiers():
    m = {"name": "x", "price_in_per_mtok": 1.0, "price_out_per_mtok": 5.0}
    cost, _wh, _est = Router([m]).true_cost(m, 1_000, 500)
    assert cost == pytest.approx((1_000 * 1.0 + 500 * 5.0) / 1e6)


def test_tier_without_cache_prices_names_the_tier_in_its_label():
    m = {
        "name": "t",
        "price_in_per_mtok": 1.0,
        "price_cache_read_per_mtok": 0.1,
        "long_context_price": {"above_tokens": 10, "price_in_per_mtok": 2.0},
    }
    c = request_cost(m, 5, cache_read=10)
    # The tier's input price, not the standard tier's cache price.
    assert c.usd == pytest.approx(15 * 2.0 / 1e6)
    assert c.estimated
    assert "over 10 tokens tier" in c.label()
    assert "in the catalog)" not in c.label()


# The four PRODUCT.md prices, costed straight from configs/models.yaml (prices read from
# the official page on 2026-12-29, recorded in each entry's prices_checked).
@pytest.mark.parametrize(
    ("name", "kind", "usd"),
    [
        ("claude-opus-5-6", "cache_read", 0.02),  # warm Opus 5.6
        ("claude-haiku-4-5", "cache_write", 0.125),  # cold Haiku 4.5
        ("claude-haiku-5-5", "cache_write", 0.0125),  # cold Haiku 5.5, standard tier (D2)
        ("claude-opus-5-6", "cache_write", 0.50),  # returning to a cold Opus
    ],
)
def test_product_prices_from_the_catalog(name, kind, usd):
    c = request_cost(_catalog_entry(name), 0, **{kind: 100_000})
    assert c.usd == pytest.approx(usd)
    assert c.tier == "standard"
    assert not c.estimated


def test_catalog_haiku_5_5_tier_over_100k_tokens():
    haiku = _catalog_entry("claude-haiku-5-5")
    assert request_cost(haiku, 1, cache_write=100_000).usd == pytest.approx(
        (1 * 0.50 + 100_000 * 0.625) / 1e6
    )
    assert request_cost(haiku, 0, cache_read=100_001, out=10).usd == pytest.approx(
        (100_001 * 0.05 + 10 * 2.50) / 1e6
    )
    assert request_cost(haiku, 0, cache_write=100_001, cache_ttl="1h").usd == pytest.approx(
        100_001 * 1.00 / 1e6
    )


def test_catalog_matches_the_test_fixtures():
    fields = ("price_in_per_mtok", "price_out_per_mtok", "price_cache_read_per_mtok",
              "price_cache_write_5m_per_mtok", "price_cache_write_1h_per_mtok")  # fmt: skip
    for fixture in (OPUS_5_6, HAIKU_4_5, HAIKU_5_5):
        entry = _catalog_entry(fixture["name"])
        assert {f: entry[f] for f in fields} == {f: fixture[f] for f in fields}
    assert _catalog_entry("claude-haiku-5-5")["long_context_price"] == HAIKU_5_5[
        "long_context_price"
    ]
