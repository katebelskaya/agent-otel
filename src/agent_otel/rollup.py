"""Subtree totals on invocation spans (SPEC.md, section 4.2).

A span processor that adds each finished span's usage, cost and call counts to its parent, and writes the
running totals onto the parent while it is still open when the parent is an `invoke_*` span. Children end
before their parents in every SDK covered here, so the parent carries complete totals when it ends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from threading import Lock
from typing import Any

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

from . import semconv as sc
from .usage import Usage


@dataclass
class _Totals:
    usage: Usage = field(default_factory=Usage)
    usage_calls: int = 0
    cost_usd: Decimal = Decimal(0)
    priced_calls: int = 0
    inference_calls: int = 0
    tool_calls: int = 0

    def merge(self, other: _Totals) -> None:
        self.usage = self.usage + other.usage
        self.usage_calls += other.usage_calls
        self.cost_usd += other.cost_usd
        self.priced_calls += other.priced_calls
        self.inference_calls += other.inference_calls
        self.tool_calls += other.tool_calls

    def to_attributes(self) -> dict[str, Any]:
        attrs: dict[str, Any] = {sc.INFERENCE_COUNT: self.inference_calls, sc.TOOL_COUNT: self.tool_calls}
        if self.usage_calls:
            attrs.update(self.usage.to_attributes())
        if self.priced_calls:
            attrs[sc.COST_TOTAL_USD] = round(float(self.cost_usd), 10)
        return attrs


class UsageRollupSpanProcessor(SpanProcessor):
    """Adds `gen_ai.usage.*`, `agent_otel.cost.total_usd` and call counts to invocation spans."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._open: dict[int, Span] = {}
        self._totals: dict[int, _Totals] = {}

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        span_id = span.get_span_context().span_id
        with self._lock:
            self._open[span_id] = span
        if (span.attributes or {}).get(sc.GEN_AI_OPERATION_NAME) in sc.INVOCATION_OPERATIONS:
            span.set_attributes({sc.INFERENCE_COUNT: 0, sc.TOOL_COUNT: 0})

    def on_end(self, span: ReadableSpan) -> None:
        span_id = span.context.span_id if span.context else 0
        with self._lock:
            self._open.pop(span_id, None)
            totals = self._totals.pop(span_id, None) or _Totals()
        attrs = span.attributes or {}
        operation = attrs.get(sc.GEN_AI_OPERATION_NAME)
        if operation in sc.INFERENCE_OPERATIONS:
            totals.inference_calls += 1
            usage = Usage.from_attributes(attrs)
            if usage is not None:
                totals.usage = totals.usage + usage
                totals.usage_calls += 1
            cost = attrs.get(sc.COST_TOTAL_USD)
            if isinstance(cost, int | float):
                totals.cost_usd += Decimal(str(cost))
                totals.priced_calls += 1
        elif operation == sc.Operation.EXECUTE_TOOL:
            totals.tool_calls += 1

        parent = span.parent
        if parent is None or not parent.is_valid:
            return
        with self._lock:
            parent_totals = self._totals.setdefault(parent.span_id, _Totals())
            parent_totals.merge(totals)
            parent_span = self._open.get(parent.span_id)
            snapshot = parent_totals.to_attributes()
        if (
            parent_span is not None
            and parent_span.is_recording()
            and (parent_span.attributes or {}).get(sc.GEN_AI_OPERATION_NAME) in sc.INVOCATION_OPERATIONS
        ):
            parent_span.set_attributes(snapshot)

    def shutdown(self) -> None:
        with self._lock:
            self._open.clear()
            self._totals.clear()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True
