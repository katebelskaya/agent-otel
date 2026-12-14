"""agent-otel: drop-in OpenTelemetry tracing and cost accounting for agent SDKs.

    import agent_otel

    provider = agent_otel.configure("otlp-http")          # or "console", "otlp-grpc", "jsonl"
    telemetry = agent_otel.GenAITelemetry(tracer_provider=provider)

Then pass `telemetry` to the integration for your SDK (see agent_otel.integrations), or use its
`invocation()`, `inference()` and `tool()` context managers around your own agent loop.
"""

from . import content, semconv
from ._version import __version__
from .content import CaptureMode
from .exporters import OTLPJsonLinesExporter, configure, memory_exporter, spans_to_otlp_json
from .pricing import Cost, ModelPrice, PricingTable
from .rollup import UsageRollupSpanProcessor
from .telemetry import GenAITelemetry
from .tree import render_tree
from .usage import Usage

__all__ = [
    "CaptureMode",
    "Cost",
    "GenAITelemetry",
    "ModelPrice",
    "OTLPJsonLinesExporter",
    "PricingTable",
    "Usage",
    "UsageRollupSpanProcessor",
    "__version__",
    "configure",
    "content",
    "memory_exporter",
    "render_tree",
    "semconv",
    "spans_to_otlp_json",
]
