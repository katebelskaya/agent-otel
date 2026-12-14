"""Tracer setup and exporters (SPEC.md, section 6)."""

from __future__ import annotations

import base64
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Lock
from typing import Any
from weakref import WeakKeyDictionary

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from .rollup import UsageRollupSpanProcessor

EXPORTERS_ENV = "AGENT_OTEL_EXPORTERS"
JSONL_PATH_ENV = "AGENT_OTEL_JSONL_PATH"
EXPORTER_NAMES = ("console", "otlp-grpc", "otlp-http", "jsonl", "memory")

_memory_exporters: WeakKeyDictionary[TracerProvider, InMemorySpanExporter] = WeakKeyDictionary()
_ID_FIELDS = ("traceId", "spanId", "parentSpanId")


def spans_to_otlp_json(spans: Sequence[ReadableSpan]) -> dict[str, Any]:
    """Encode spans as one OTLP/JSON `ExportTraceServiceRequest`: hex ids and integer enums."""
    from google.protobuf.json_format import MessageToDict
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    document = MessageToDict(encode_spans(spans), use_integers_for_enums=True)
    _hex_ids(document)
    return document


def _hex_ids(node: Any) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _ID_FIELDS and isinstance(value, str):
                node[key] = base64.b64decode(value).hex()
            else:
                _hex_ids(value)
    elif isinstance(node, list):
        for item in node:
            _hex_ids(item)


class OTLPJsonLinesExporter(SpanExporter):
    """Appends one OTLP/JSON request per export call to a file, one per line.

    The OpenTelemetry Collector's `otlpjsonfile` receiver can replay the file into any backend.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not spans:
            return SpanExportResult.SUCCESS
        line = json.dumps(spans_to_otlp_json(spans), separators=(",", ":"))
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _names(exporters: str | Sequence[str] | None) -> list[str]:
    if exporters is None:
        exporters = os.environ.get(EXPORTERS_ENV) or "console"
    if isinstance(exporters, str):
        exporters = exporters.split(",")
    names = [name.strip().lower() for name in exporters if name.strip()]
    for name in names:
        if name not in EXPORTER_NAMES:
            raise ValueError(f"unknown exporter {name!r}; choose from {', '.join(EXPORTER_NAMES)}")
    return names


def _build(
    name: str,
    *,
    endpoint: str | None,
    headers: Mapping[str, str] | None,
    jsonl_path: str | os.PathLike[str] | None,
    insecure: bool | None,
) -> SpanExporter:
    if name == "console":
        return ConsoleSpanExporter(out=sys.stdout)  # the stdout of now, not of import time
    if name == "memory":
        return InMemorySpanExporter()
    if name == "jsonl":
        return OTLPJsonLinesExporter(jsonl_path or os.environ.get(JSONL_PATH_ENV) or "traces.otlp.jsonl")
    kwargs: dict[str, Any] = {}
    if endpoint:
        kwargs["endpoint"] = endpoint
    if headers:
        kwargs["headers"] = dict(headers)
    if name == "otlp-grpc":
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError("otlp-grpc needs the 'otlp' extra: pip install 'agent-otel[otlp]'") from exc
        if insecure is not None:
            kwargs["insecure"] = insecure
        return OTLPSpanExporter(**kwargs)
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter as HTTPExporter
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError("otlp-http needs the 'otlp' extra: pip install 'agent-otel[otlp]'") from exc
    return HTTPExporter(**kwargs)


def configure(
    exporters: str | Sequence[str] | None = None,
    *,
    service_name: str | None = None,
    resource_attributes: Mapping[str, Any] | None = None,
    endpoint: str | None = None,
    headers: Mapping[str, str] | None = None,
    jsonl_path: str | os.PathLike[str] | None = None,
    insecure: bool | None = None,
    batch: bool = True,
    rollup: bool = True,
    set_global: bool = True,
) -> TracerProvider:
    """Build a TracerProvider with the roll-up processor and the named exporters.

    `exporters` is a name or a list of names from EXPORTER_NAMES; AGENT_OTEL_EXPORTERS when omitted, else
    `console`. OTLP exporters read the standard OTEL_EXPORTER_OTLP_* variables for whatever is not passed.
    """
    names = _names(exporters)
    attributes: dict[str, Any] = dict(resource_attributes or {})
    if service_name:
        attributes["service.name"] = service_name
    elif not os.environ.get("OTEL_SERVICE_NAME"):
        attributes.setdefault("service.name", "agent-app")
    provider = TracerProvider(resource=Resource.create(attributes))
    if rollup:
        provider.add_span_processor(UsageRollupSpanProcessor())
    for name in names:
        exporter = _build(name, endpoint=endpoint, headers=headers, jsonl_path=jsonl_path, insecure=insecure)
        if isinstance(exporter, InMemorySpanExporter):
            _memory_exporters[provider] = exporter
        use_batch = batch and name not in ("memory",)
        provider.add_span_processor(
            BatchSpanProcessor(exporter) if use_batch else SimpleSpanProcessor(exporter)
        )
    if set_global:
        trace.set_tracer_provider(provider)
    return provider


def memory_exporter(provider: TracerProvider) -> InMemorySpanExporter | None:
    """The in-memory exporter that `configure(..., 'memory')` attached to this provider, if any."""
    return _memory_exporters.get(provider)
