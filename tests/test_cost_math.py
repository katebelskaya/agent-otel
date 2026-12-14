"""A1: cost math against a small explicit price table."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from agent_otel import PricingTable, Usage

TABLE = PricingTable.from_dict(
    {
        "schema_version": 1,
        "models": {
            "plain-model": {"provider": "openai", "input": 2.00, "output": 10.00},
            "cached-model": {"provider": "openai", "input": 2.00, "cache_read": 0.50, "output": 8.00},
            "claude-like": {
                "provider": "anthropic",
                "input": 3.00,
                "cache_write": 3.75,
                "cache_read": 0.30,
                "output": 15.00,
            },
            "tiered-model": {
                "provider": "gcp.gemini",
                "input": 2.00,
                "cache_read": 0.20,
                "output": 12.00,
                "long_context": {
                    "above_input_tokens": 200_000,
                    "input": 4.00,
                    "cache_read": 0.40,
                    "output": 18.00,
                },
            },
            "partial-tier": {
                "provider": "openai",
                "input": 1.00,
                "output": 5.00,
                "long_context": {"above_input_tokens": 1000, "input": 2.00},
            },
            "dated-model": {
                "provider": "gcp.gemini",
                "schedule": [
                    {"input": 0.75, "cache_read": 0.075, "output": 3.75},
                    {"from": "2027-01-01", "input": 1.50, "cache_read": 0.15, "output": 7.50},
                ],
            },
        },
    }
)


def test_plain_input_and_output():
    cost = TABLE.cost("plain-model", Usage(input_tokens=1000, output_tokens=500))
    assert cost is not None
    assert cost.input_usd == Decimal("0.002")
    assert cost.output_usd == Decimal("0.005")
    assert cost.total_usd == Decimal("0.007")
    assert cost.pricing_key == "plain-model"
    assert cost.tier == "base"


def test_cached_tokens_are_part_of_input_and_billed_at_cache_price():
    usage = Usage(input_tokens=10_000, output_tokens=1000, cache_read_input_tokens=4000)
    cost = TABLE.cost("cached-model", usage)
    assert cost is not None
    assert cost.input_usd == Decimal("0.012")  # 6000 uncached * 2.00
    assert cost.cache_read_usd == Decimal("0.002")  # 4000 * 0.50
    assert cost.output_usd == Decimal("0.008")
    assert cost.total_usd == Decimal("0.022")


def test_anthropic_cache_write_and_read():
    usage = Usage.from_anthropic(
        {
            "input_tokens": 100,
            "cache_creation_input_tokens": 2000,
            "cache_read_input_tokens": 5000,
            "output_tokens": 300,
        }
    )
    assert usage.input_tokens == 7100
    cost = TABLE.cost("claude-like", usage)
    assert cost is not None
    assert cost.input_usd == Decimal("0.0003")
    assert cost.cache_write_usd == Decimal("0.0075")
    assert cost.cache_read_usd == Decimal("0.0015")
    assert cost.output_usd == Decimal("0.0045")
    assert cost.total_usd == Decimal("0.0138")


def test_reasoning_tokens_are_not_billed_twice():
    with_reasoning = Usage(input_tokens=100, output_tokens=1000, reasoning_output_tokens=800)
    without = Usage(input_tokens=100, output_tokens=1000)
    a = TABLE.cost("plain-model", with_reasoning)
    b = TABLE.cost("plain-model", without)
    assert a is not None
    assert b is not None
    assert a.total_usd == b.total_usd == Decimal("0.0102")


def test_long_context_tier_applies_to_the_whole_call():
    above = TABLE.cost("tiered-model", Usage(input_tokens=250_000, output_tokens=1000))
    assert above is not None
    assert above.tier == "long_context"
    assert above.total_usd == Decimal("1.018")  # 250000*4 + 1000*18, per 1M


def test_long_context_threshold_is_strictly_above():
    at_limit = TABLE.cost("tiered-model", Usage(input_tokens=200_000, output_tokens=1000))
    assert at_limit is not None
    assert at_limit.tier == "base"
    assert at_limit.total_usd == Decimal("0.412")


def test_tier_keeps_base_prices_it_does_not_override():
    cost = TABLE.cost("partial-tier", Usage(input_tokens=2000, output_tokens=1000))
    assert cost is not None
    assert cost.input_usd == Decimal("0.004")  # tier input 2.00
    assert cost.output_usd == Decimal("0.005")  # base output 5.00


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 12, 31), Decimal("4.5")),
        (date(2027, 1, 1), Decimal("9")),
        (date(2027, 6, 1), Decimal("9")),
    ],
)
def test_dated_schedule_picks_the_price_in_force(day, expected):
    cost = TABLE.cost("dated-model", Usage(input_tokens=1_000_000, output_tokens=1_000_000), at=day)
    assert cost is not None
    assert cost.total_usd == expected


def test_cache_prices_fall_back_to_input_price():
    usage = Usage(
        input_tokens=1000, output_tokens=0, cache_read_input_tokens=400, cache_write_input_tokens=100
    )
    cost = TABLE.cost("plain-model", usage)
    assert cost is not None
    assert cost.total_usd == Decimal("0.002")  # every input token at 2.00


def test_unknown_model_has_no_cost():
    assert TABLE.cost("no-such-model", Usage(input_tokens=1, output_tokens=1)) is None
    assert TABLE.cost(None, Usage(input_tokens=1, output_tokens=1)) is None


def test_exact_decimal_arithmetic():
    cost = TABLE.cost("plain-model", Usage(input_tokens=1, output_tokens=0))
    assert cost is not None
    assert cost.total_usd == Decimal("0.000002")


def test_cached_count_larger_than_input_is_clamped():
    usage = Usage(input_tokens=100, output_tokens=0, cache_read_input_tokens=150)
    cost = TABLE.cost("cached-model", usage)
    assert cost is not None
    assert cost.input_usd == Decimal("0")
    assert cost.cache_read_usd == Decimal("0.000075")


def test_merged_table_overrides_and_extends():
    override = PricingTable.from_dict(
        {
            "models": {
                "plain-model": {"input": 1.00, "output": 1.00},
                "new-model": {"input": 3.0, "output": 3.0},
            }
        }
    )
    merged = TABLE.merged(override)
    plain = merged.cost("plain-model", Usage(input_tokens=1_000_000))
    new = merged.cost("new-model", Usage(output_tokens=1_000_000))
    assert plain is not None
    assert plain.total_usd == Decimal("1")
    assert new is not None
    assert new.total_usd == Decimal("3")
    assert TABLE.cost("new-model", Usage(output_tokens=1)) is None


def test_default_table_loads_and_has_sources():
    table = PricingTable.default()
    assert len(table) >= 25
    for entry in table.models():
        assert entry.provider, entry.key
        assert table.source_for(entry.provider), entry.provider
    mini = table.cost("gpt-4o-mini", Usage(input_tokens=1_000_000, output_tokens=1_000_000))
    assert mini is not None
    assert mini.total_usd == Decimal("0.75")  # 0.15 in + 0.60 out


def test_pricing_file_from_environment(tmp_path, monkeypatch):
    path = tmp_path / "prices.yaml"
    path.write_text("models:\n  in-house-model:\n    provider: openai\n    input: 1.0\n    output: 2.0\n")
    monkeypatch.setenv("AGENT_OTEL_PRICING_FILE", str(path))
    table = PricingTable.from_env()
    cost = table.cost("in-house-model", Usage(input_tokens=1_000_000, output_tokens=1_000_000))
    assert cost is not None
    assert cost.total_usd == Decimal("3")
    assert table.cost("gpt-4o-mini", Usage(input_tokens=1)) is not None  # defaults still there


def test_bad_table_is_rejected():
    with pytest.raises(ValueError, match="output"):
        PricingTable.from_dict({"models": {"broken": {"input": 1.0}}})
    with pytest.raises(ValueError, match="negative"):
        PricingTable.from_dict({"models": {"broken": {"input": -1.0, "output": 1.0}}})
