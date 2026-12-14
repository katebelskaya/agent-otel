"""Pricing table and cost math (SPEC.md, sections 4.2 and 4.3).

Prices are USD per 1M tokens. Arithmetic uses Decimal so a cost is exact; span attributes get floats.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from decimal import Decimal
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .usage import Usage

PER_TOKENS = Decimal(1_000_000)
PRICING_FILE_ENV = "AGENT_OTEL_PRICING_FILE"

_PATH_PREFIXES = (
    "publishers/google/models/",
    "models/",
    "openai/",
    "anthropic/",
    "google/",
    "gemini/",
    "vertex_ai/",
    "bedrock/",
    "azure/",
    "azure_ai/",
)
_BEDROCK_PREFIX = re.compile(
    r"^(?:(?:global|us|us-gov|eu|apac|jp|au|ca)\.)?(?:anthropic|amazon|meta|mistral|cohere|ai21|deepseek|openai)\."
)
_BEDROCK_VERSION = re.compile(r"-v\d+(?::\d+)?$")
_VERTEX_VERSION = re.compile(r"@(?:\d{8}|\d{3}|latest)$")
_VERSION_SUFFIX = re.compile(r"(?:-(?:\d{8}|\d{4}-\d{2}-\d{2}|\d{3}|latest))+")


@dataclass(frozen=True, slots=True)
class LongContextTier:
    """Prices for a whole call whose input is above `above_input_tokens`; None keeps the base price."""

    above_input_tokens: int
    input: Decimal | None = None
    output: Decimal | None = None
    cache_read: Decimal | None = None
    cache_write: Decimal | None = None


@dataclass(frozen=True, slots=True)
class PriceSet:
    input: Decimal
    output: Decimal
    cache_read: Decimal | None = None
    cache_write: Decimal | None = None
    long_context: LongContextTier | None = None

    def for_input(self, input_tokens: int) -> tuple[PriceSet, str]:
        tier = self.long_context
        if tier is None or input_tokens <= tier.above_input_tokens:
            return self, "base"
        return (
            replace(
                self,
                input=tier.input if tier.input is not None else self.input,
                output=tier.output if tier.output is not None else self.output,
                cache_read=tier.cache_read if tier.cache_read is not None else self.cache_read,
                cache_write=tier.cache_write if tier.cache_write is not None else self.cache_write,
                long_context=None,
            ),
            "long_context",
        )


@dataclass(frozen=True, slots=True)
class ModelPrice:
    key: str
    provider: str | None
    aliases: tuple[str, ...]
    schedule: tuple[tuple[date | None, PriceSet], ...]

    def prices_on(self, day: date) -> PriceSet:
        """The price set in force on `day`: the latest entry whose start date is not after it."""
        chosen = self.schedule[0][1]
        for start, prices in self.schedule:
            if start is None or start <= day:
                chosen = prices
        return chosen


@dataclass(frozen=True, slots=True)
class Cost:
    input_usd: Decimal
    output_usd: Decimal
    cache_read_usd: Decimal
    cache_write_usd: Decimal
    pricing_key: str
    tier: str

    @property
    def total_usd(self) -> Decimal:
        return self.input_usd + self.output_usd + self.cache_read_usd + self.cache_write_usd


def _decimal(value: Any, field: str, key: str) -> Decimal:
    try:
        amount = Decimal(str(value))
    except Exception as exc:
        raise ValueError(f"{key}: {field} price {value!r} is not a number") from exc
    if amount < 0:
        raise ValueError(f"{key}: negative {field} price")
    return amount


def _optional(data: Mapping[str, Any], field: str, key: str) -> Decimal | None:
    return None if data.get(field) is None else _decimal(data[field], field, key)


def _price_set(data: Mapping[str, Any], key: str) -> PriceSet:
    for field in ("input", "output"):
        if data.get(field) is None:
            raise ValueError(f"{key}: a price set needs both input and output prices (missing {field})")
    tier = None
    if data.get("long_context"):
        raw = data["long_context"]
        if "above_input_tokens" not in raw:
            raise ValueError(f"{key}: long_context needs above_input_tokens")
        tier = LongContextTier(
            above_input_tokens=int(raw["above_input_tokens"]),
            input=_optional(raw, "input", key),
            output=_optional(raw, "output", key),
            cache_read=_optional(raw, "cache_read", key),
            cache_write=_optional(raw, "cache_write", key),
        )
    return PriceSet(
        input=_decimal(data["input"], "input", key),
        output=_decimal(data["output"], "output", key),
        cache_read=_optional(data, "cache_read", key),
        cache_write=_optional(data, "cache_write", key),
        long_context=tier,
    )


def _model_price(key: str, data: Mapping[str, Any]) -> ModelPrice:
    entries: list[tuple[date | None, PriceSet]] = []
    if data.get("schedule"):
        for item in data["schedule"]:
            start = item.get("from")
            day = start if isinstance(start, date) else (date.fromisoformat(str(start)) if start else None)
            entries.append((day, _price_set(item, key)))
    else:
        entries.append((None, _price_set(data, key)))
    entries.sort(key=lambda entry: entry[0] or date.min)
    aliases = tuple(PricingTable.normalize_model_name(a) for a in data.get("aliases", ()) or ())
    return ModelPrice(key=key, provider=data.get("provider"), aliases=aliases, schedule=tuple(entries))


class PricingTable:
    """Model prices with name matching, dated schedules and long-context tiers."""

    def __init__(self, models: Iterable[ModelPrice], sources: Mapping[str, Mapping[str, Any]] | None = None):
        self._models: dict[str, ModelPrice] = {}
        for model in models:
            self._models[PricingTable.normalize_model_name(model.key)] = model
        self._sources = {k: dict(v) for k, v in (sources or {}).items()}
        self._lookups: dict[str, ModelPrice | None] = {}  # the table never changes, so answers can be kept
        self._index: dict[str, ModelPrice] = {}
        for name, model in self._models.items():
            self._index[name] = model
            for alias in model.aliases:
                self._index.setdefault(alias, model)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PricingTable:
        models = data.get("models") or {}
        if not isinstance(models, Mapping):
            raise ValueError("pricing table: 'models' must be a mapping of model name to prices")
        return cls(
            (_model_price(str(key), value or {}) for key, value in models.items()),
            data.get("sources") or {},
        )

    @classmethod
    def from_yaml(cls, source: str | Path) -> PricingTable:
        """Load a table from a YAML file path or from YAML text."""
        text = Path(source).read_text(encoding="utf-8") if _looks_like_path(source) else str(source)
        return cls.from_dict(yaml.safe_load(text) or {})

    @classmethod
    def default(cls) -> PricingTable:
        """The packaged default table (src/agent_otel/data/pricing.yaml)."""
        return _default_table()

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> PricingTable:
        """The default table, merged with the file named by AGENT_OTEL_PRICING_FILE when it is set."""
        env = os.environ if environ is None else environ
        path = env.get(PRICING_FILE_ENV)
        table = cls.default()
        return table.merged(cls.from_yaml(Path(path))) if path else table

    def merged(self, other: PricingTable) -> PricingTable:
        """A new table: this one's entries, replaced or extended by `other`'s."""
        models = {**self._models, **other._models}
        sources = {**self._sources, **other._sources}
        return PricingTable(models.values(), sources)

    @staticmethod
    def normalize_model_name(name: str) -> str:
        normalized = name.strip().lower()
        stripped = True
        while stripped:
            stripped = False
            for prefix in _PATH_PREFIXES:
                if normalized.startswith(prefix):
                    normalized = normalized[len(prefix) :]
                    stripped = True
        normalized = _BEDROCK_PREFIX.sub("", normalized, count=1)
        normalized = _BEDROCK_VERSION.sub("", normalized)
        return _VERTEX_VERSION.sub("", normalized)

    def lookup(self, name: str | None) -> ModelPrice | None:
        """The entry for a model name: exact key or alias, else the longest key plus a version suffix."""
        if not name:
            return None
        if name in self._lookups:
            return self._lookups[name]
        found = self._match(self.normalize_model_name(name))
        if len(self._lookups) < 4096:  # bounded: model names come from responses, not from users
            self._lookups[name] = found
        return found

    def _match(self, normalized: str) -> ModelPrice | None:
        if not normalized:
            return None
        exact = self._index.get(normalized)
        if exact is not None:
            return exact
        best: tuple[int, ModelPrice] | None = None
        for key, model in self._index.items():
            matches = normalized.startswith(key) and _VERSION_SUFFIX.fullmatch(normalized[len(key) :])
            if matches and (best is None or len(key) > best[0]):
                best = (len(key), model)
        return best[1] if best else None

    def cost(self, model: str | None, usage: Usage, at: date | datetime | None = None) -> Cost | None:
        """The cost of one call, or None when the model is not in the table."""
        entry = self.lookup(model)
        if entry is None:
            return None
        if at is None:
            day = datetime.now(UTC).date()
        elif isinstance(at, datetime):
            day = at.date()
        else:
            day = at
        prices, tier = entry.prices_on(day).for_input(usage.input_tokens)
        cache_read_price = prices.cache_read if prices.cache_read is not None else prices.input
        cache_write_price = prices.cache_write if prices.cache_write is not None else prices.input
        uncached = max(usage.input_tokens - usage.cache_read_input_tokens - usage.cache_write_input_tokens, 0)
        return Cost(
            input_usd=Decimal(uncached) * prices.input / PER_TOKENS,
            output_usd=Decimal(usage.output_tokens) * prices.output / PER_TOKENS,
            cache_read_usd=Decimal(usage.cache_read_input_tokens) * cache_read_price / PER_TOKENS,
            cache_write_usd=Decimal(usage.cache_write_input_tokens) * cache_write_price / PER_TOKENS,
            pricing_key=entry.key,
            tier=tier,
        )

    def models(self) -> list[ModelPrice]:
        return list(self._models.values())

    def source_for(self, provider: str) -> dict[str, Any] | None:
        return self._sources.get(provider)

    def __len__(self) -> int:
        return len(self._models)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.lookup(name) is not None


def _looks_like_path(source: str | Path) -> bool:
    if isinstance(source, Path):
        return True
    return "\n" not in source and source.endswith((".yaml", ".yml"))


@lru_cache(maxsize=1)
def _default_table() -> PricingTable:
    text = resources.files("agent_otel").joinpath("data", "pricing.yaml").read_text(encoding="utf-8")
    return PricingTable.from_dict(yaml.safe_load(text))
