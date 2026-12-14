"""Helpers for testing instrumented code: capture spans and metrics in memory, look them up, check them.

from agent_otel.testing import capture

cap = capture()
run_my_agent(telemetry=cap.telemetry)
assert cap.findings() == []
print(cap.tree())
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ..conformance import Finding, check_spans
from ..content import CaptureMode
from ..pricing import PricingTable
from ..rollup import UsageRollupSpanProcessor
from ..telemetry import GenAITelemetry
from ..tree import render_tree


class SpanCapture:
    """Finished spans (and metrics, when enabled) of one in-memory tracer provider."""

    def __init__(
        self,
        provider: TracerProvider,
        exporter: InMemorySpanExporter,
        telemetry: GenAITelemetry,
        metric_reader: InMemoryMetricReader | None = None,
    ):
        self.provider = provider
        self.exporter = exporter
        self.telemetry = telemetry
        self.metric_reader = metric_reader

    @property
    def spans(self) -> list[ReadableSpan]:
        return list(self.exporter.get_finished_spans())

    def spans_named(self, name: str) -> list[ReadableSpan]:
        return [span for span in self.spans if span.name == name]

    def span(self, name: str) -> ReadableSpan:
        """The one finished span with this name; fails with the names seen when there is not exactly one."""
        found = self.spans_named(name)
        if len(found) != 1:
            names = sorted(span.name for span in self.spans)
            raise AssertionError(f"expected one span named {name!r}, found {len(found)}; spans: {names}")
        return found[0]

    def parent(self, span: ReadableSpan) -> ReadableSpan | None:
        if span.parent is None:
            return None
        return next((s for s in self.spans if s.context.span_id == span.parent.span_id), None)

    def children(self, span: ReadableSpan) -> list[ReadableSpan]:
        span_id = span.context.span_id
        kids = [s for s in self.spans if s.parent is not None and s.parent.span_id == span_id]
        return sorted(kids, key=lambda s: s.start_time or 0)

    def child_names(self, span: ReadableSpan) -> list[str]:
        return [child.name for child in self.children(span)]

    def tree(self) -> str:
        return render_tree(self.spans)

    def findings(self, capture_content: bool | None = None) -> list[Finding]:
        if capture_content is None:
            capture_content = self.telemetry.captures_content
        return check_spans(self.spans, capture_content=capture_content)

    def metric(self, name: str) -> list[Any]:
        """Data points of one metric (empty when metrics are off or nothing was recorded)."""
        if self.metric_reader is None:
            return []
        data = self.metric_reader.get_metrics_data()
        points: list[Any] = []
        for resource_metrics in data.resource_metrics if data else []:
            for scope_metrics in resource_metrics.scope_metrics:
                for metric in scope_metrics.metrics:
                    if metric.name == name:
                        points.extend(metric.data.data_points)
        return points

    def clear(self) -> None:
        self.exporter.clear()


def capture(
    *,
    pricing: PricingTable | None = None,
    capture_content: CaptureMode | str | bool | None = None,
    max_content_chars: int | None = None,
    cost_attribute_aliases: Sequence[str] = (),
    metrics: bool = False,
    rollup: bool = True,
) -> SpanCapture:
    """A fresh in-memory tracer provider (with roll-up) and a GenAITelemetry bound to it."""
    provider = TracerProvider()
    if rollup:
        provider.add_span_processor(UsageRollupSpanProcessor())
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader() if metrics else None
    meter_provider = MeterProvider(metric_readers=[reader]) if reader else None
    telemetry = GenAITelemetry(
        tracer_provider=provider,
        meter_provider=meter_provider,
        pricing=pricing,
        capture_content=capture_content,
        max_content_chars=max_content_chars,
        cost_attribute_aliases=cost_attribute_aliases,
    )
    return SpanCapture(provider, exporter, telemetry, reader)
