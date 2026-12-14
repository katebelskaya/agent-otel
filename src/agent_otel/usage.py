"""Token usage in the shape the GenAI conventions define, with one normalizer per provider format.

The conventions say `gen_ai.usage.input_tokens` SHOULD include cache reads and writes, and
`gen_ai.usage.output_tokens` SHOULD include reasoning tokens. Providers report these counts in different
ways; each `from_*` method maps one format onto that rule (SPEC.md, section 4.1).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from . import semconv as sc


def _get(source: Any, key: str) -> Any:
    """Read `key` from a mapping, a dataclass, a pydantic model or any object with attributes."""
    if source is None:
        return None
    if isinstance(source, Mapping):
        return source.get(key)
    return getattr(source, key, None)


def _int(source: Any, key: str) -> int:
    value = _get(source, key)
    if value is None or isinstance(value, bool):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


@dataclass(frozen=True, slots=True)
class Usage:
    """Token counts for one model call (or a sum of calls), normalized to the conventions."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    reasoning_output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_input_tokens + other.cache_read_input_tokens,
            self.cache_write_input_tokens + other.cache_write_input_tokens,
            self.reasoning_output_tokens + other.reasoning_output_tokens,
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def is_empty(self) -> bool:
        return self == Usage()

    def to_attributes(self) -> dict[str, int]:
        """Span attributes: input and output always, the detail counts only when non-zero."""
        attrs = {
            sc.GEN_AI_USAGE_INPUT_TOKENS: self.input_tokens,
            sc.GEN_AI_USAGE_OUTPUT_TOKENS: self.output_tokens,
        }
        if self.cache_read_input_tokens:
            attrs[sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] = self.cache_read_input_tokens
        if self.cache_write_input_tokens:
            attrs[sc.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS] = self.cache_write_input_tokens
        if self.reasoning_output_tokens:
            attrs[sc.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] = self.reasoning_output_tokens
        return attrs

    @classmethod
    def from_attributes(cls, attributes: Mapping[str, Any]) -> Usage | None:
        """Read usage back from span attributes; None when the span has no usage."""
        if sc.GEN_AI_USAGE_INPUT_TOKENS not in attributes and sc.GEN_AI_USAGE_OUTPUT_TOKENS not in attributes:
            return None
        return cls(
            _int(attributes, sc.GEN_AI_USAGE_INPUT_TOKENS),
            _int(attributes, sc.GEN_AI_USAGE_OUTPUT_TOKENS),
            _int(attributes, sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS),
            _int(attributes, sc.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS),
            _int(attributes, sc.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS),
        )

    @classmethod
    def from_openai_chat(cls, usage: Any) -> Usage:
        """OpenAI Chat Completions `usage`: prompt counts already include cached tokens."""
        prompt_details = _get(usage, "prompt_tokens_details")
        completion_details = _get(usage, "completion_tokens_details")
        return cls(
            input_tokens=_int(usage, "prompt_tokens"),
            output_tokens=_int(usage, "completion_tokens"),
            cache_read_input_tokens=_int(prompt_details, "cached_tokens"),
            cache_write_input_tokens=_int(prompt_details, "cache_write_tokens"),
            reasoning_output_tokens=_int(completion_details, "reasoning_tokens"),
        )

    @classmethod
    def from_openai_responses(cls, usage: Any) -> Usage:
        """OpenAI Responses API usage, also the shape of the OpenAI Agents SDK `Usage`."""
        input_details = _get(usage, "input_tokens_details")
        output_details = _get(usage, "output_tokens_details")
        return cls(
            input_tokens=_int(usage, "input_tokens"),
            output_tokens=_int(usage, "output_tokens"),
            cache_read_input_tokens=_int(input_details, "cached_tokens"),
            cache_write_input_tokens=_int(input_details, "cache_write_tokens"),
            reasoning_output_tokens=_int(output_details, "reasoning_tokens"),
        )

    @classmethod
    def from_anthropic(cls, usage: Any) -> Usage:
        """Anthropic Messages usage: `input_tokens` excludes cache reads and writes, so add them back."""
        cache_read = _int(usage, "cache_read_input_tokens")
        cache_write = _int(usage, "cache_creation_input_tokens")
        return cls(
            input_tokens=_int(usage, "input_tokens") + cache_read + cache_write,
            output_tokens=_int(usage, "output_tokens"),
            cache_read_input_tokens=cache_read,
            cache_write_input_tokens=cache_write,
        )

    @classmethod
    def from_gemini(cls, usage_metadata: Any) -> Usage:
        """Gemini `usage_metadata`: thinking tokens come apart from candidates and bill as output."""
        thoughts = _int(usage_metadata, "thoughts_token_count")
        return cls(
            input_tokens=_int(usage_metadata, "prompt_token_count")
            + _int(usage_metadata, "tool_use_prompt_token_count"),
            output_tokens=_int(usage_metadata, "candidates_token_count") + thoughts,
            cache_read_input_tokens=_int(usage_metadata, "cached_content_token_count"),
            reasoning_output_tokens=thoughts,
        )

    @classmethod
    def from_langchain(cls, usage_metadata: Any) -> Usage:
        """LangChain `UsageMetadata`: already totals, with optional detail dictionaries."""
        input_details = _get(usage_metadata, "input_token_details")
        output_details = _get(usage_metadata, "output_token_details")
        return cls(
            input_tokens=_int(usage_metadata, "input_tokens"),
            output_tokens=_int(usage_metadata, "output_tokens"),
            cache_read_input_tokens=_int(input_details, "cache_read"),
            cache_write_input_tokens=_int(input_details, "cache_creation"),
            reasoning_output_tokens=_int(output_details, "reasoning"),
        )

    @classmethod
    def from_agent_framework(cls, usage_details: Any) -> Usage:
        """Microsoft Agent Framework `UsageDetails`."""
        return cls(
            input_tokens=_int(usage_details, "input_token_count"),
            output_tokens=_int(usage_details, "output_token_count"),
            cache_read_input_tokens=_int(usage_details, "cache_read_input_token_count"),
            cache_write_input_tokens=_int(usage_details, "cache_creation_input_token_count"),
            reasoning_output_tokens=_int(usage_details, "reasoning_output_token_count"),
        )
