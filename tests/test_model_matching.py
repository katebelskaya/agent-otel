"""A2: model-name matching against the default pricing table."""

from __future__ import annotations

import pytest

from agent_otel import PricingTable

TABLE = PricingTable.default()


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("gpt-4o-mini", "gpt-4o-mini"),
        ("GPT-4o-Mini", "gpt-4o-mini"),
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
        ("gpt-4o-2024-08-06", "gpt-4o"),
        ("gpt-4.1-mini", "gpt-4.1-mini"),
        ("openai/gpt-4.1-mini", "gpt-4.1-mini"),
        ("azure/gpt-4.1", "gpt-4.1"),
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        ("claude-haiku-4-5@20251001", "claude-haiku-4-5"),
        ("anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
        ("global.anthropic.claude-fable-5-2", "claude-fable-5-2"),
        ("us.anthropic.claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("anthropic/claude-opus-5-5", "claude-opus-5-5"),
        ("models/gemini-3.8-flash", "gemini-3.8-flash"),
        ("gemini/gemini-4-neon", "gemini-4-neon"),
        ("gemini-3.1-flash-lite-001", "gemini-3.1-flash-lite"),
        ("gpt-5.4-mini-latest", "gpt-5.4-mini"),
    ],
)
def test_names_resolve_to_entries(name, key):
    entry = TABLE.lookup(name)
    assert entry is not None, name
    assert entry.key == key


@pytest.mark.parametrize(
    "name",
    [
        "gpt-4o-audio-preview",  # a different product, not a dated gpt-4o
        "gpt-4",  # shorter than any key
        "claude-haiku-4",  # not claude-haiku-4-5
        "my-fine-tune",
        "",
    ],
)
def test_no_guessing(name):
    assert TABLE.lookup(name) is None


def test_longest_key_wins():
    assert TABLE.lookup("gpt-4.1-mini-2025-04-14").key == "gpt-4.1-mini"
    assert TABLE.lookup("gpt-4.1-2025-04-14").key == "gpt-4.1"


def test_normalize_model_name():
    assert PricingTable.normalize_model_name(" Models/Gemini-3.8-Flash ") == "gemini-3.8-flash"
    assert PricingTable.normalize_model_name("eu.anthropic.claude-sonnet-4-6-v1:0") == "claude-sonnet-4-6"
    assert PricingTable.normalize_model_name("claude-sonnet-4-6@20260101") == "claude-sonnet-4-6"


def test_aliases_from_the_table():
    table = PricingTable.from_dict(
        {"models": {"house-model": {"provider": "openai", "input": 1, "output": 1, "aliases": ["hm-prod"]}}}
    )
    assert table.lookup("hm-prod").key == "house-model"
