"""A3: usage normalizers, one per provider format (SPEC 4.1)."""

from __future__ import annotations

from types import SimpleNamespace

from agent_otel import Usage
from agent_otel import semconv as sc


def test_openai_chat_completions():
    usage = Usage.from_openai_chat(
        {
            "prompt_tokens": 1200,
            "completion_tokens": 300,
            "total_tokens": 1500,
            "prompt_tokens_details": {"cached_tokens": 1024},
            "completion_tokens_details": {"reasoning_tokens": 128},
        }
    )
    assert usage == Usage(
        input_tokens=1200, output_tokens=300, cache_read_input_tokens=1024, reasoning_output_tokens=128
    )


def test_openai_responses_with_objects():
    raw = SimpleNamespace(
        input_tokens=900,
        output_tokens=50,
        input_tokens_details=SimpleNamespace(cached_tokens=600, cache_write_tokens=100),
        output_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )
    usage = Usage.from_openai_responses(raw)
    assert usage == Usage(
        input_tokens=900, output_tokens=50, cache_read_input_tokens=600, cache_write_input_tokens=100
    )


def test_anthropic_adds_cache_counts_to_input():
    usage = Usage.from_anthropic(
        SimpleNamespace(
            input_tokens=12, cache_creation_input_tokens=3000, cache_read_input_tokens=0, output_tokens=40
        )
    )
    assert usage.input_tokens == 3012
    assert usage.cache_write_input_tokens == 3000
    assert usage.output_tokens == 40


def test_gemini_adds_thoughts_to_output():
    usage = Usage.from_gemini(
        {
            "prompt_token_count": 800,
            "candidates_token_count": 120,
            "thoughts_token_count": 400,
            "cached_content_token_count": 512,
            "tool_use_prompt_token_count": 30,
            "total_token_count": 1350,
        }
    )
    assert usage == Usage(
        input_tokens=830, output_tokens=520, cache_read_input_tokens=512, reasoning_output_tokens=400
    )


def test_langchain_usage_metadata():
    usage = Usage.from_langchain(
        {
            "input_tokens": 350,
            "output_tokens": 240,
            "total_tokens": 590,
            "input_token_details": {"cache_read": 100, "cache_creation": 200},
            "output_token_details": {"reasoning": 200},
        }
    )
    assert usage == Usage(
        input_tokens=350,
        output_tokens=240,
        cache_read_input_tokens=100,
        cache_write_input_tokens=200,
        reasoning_output_tokens=200,
    )


def test_agent_framework_usage_details():
    usage = Usage.from_agent_framework(
        {
            "input_token_count": 40,
            "output_token_count": 9,
            "total_token_count": 49,
            "cache_read_input_token_count": 32,
        }
    )
    assert usage == Usage(input_tokens=40, output_tokens=9, cache_read_input_tokens=32)


def test_missing_and_none_values_are_zero():
    assert Usage.from_openai_chat(None) == Usage()
    assert Usage.from_gemini({"prompt_token_count": None, "candidates_token_count": 5}) == Usage(
        output_tokens=5
    )
    assert Usage.from_anthropic({}) == Usage()


def test_addition_and_totals():
    total = Usage(input_tokens=10, output_tokens=2) + Usage(
        input_tokens=5, output_tokens=1, cache_read_input_tokens=3
    )
    assert total == Usage(input_tokens=15, output_tokens=3, cache_read_input_tokens=3)
    assert total.total_tokens == 18


def test_attributes_skip_zero_detail_counts():
    attrs = Usage(input_tokens=10, output_tokens=0).to_attributes()
    assert attrs == {sc.GEN_AI_USAGE_INPUT_TOKENS: 10, sc.GEN_AI_USAGE_OUTPUT_TOKENS: 0}
    full = Usage(5, 6, 1, 2, 3).to_attributes()
    assert full[sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 1
    assert full[sc.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS] == 2
    assert full[sc.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 3
