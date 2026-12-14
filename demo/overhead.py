"""What the instrumentation costs: time per span, agent-otel against a plain OpenTelemetry span.

Both run on the same in-memory pipeline. The agent-otel numbers include usage attributes, the pricing
lookup and cost math, and the roll-up processor.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_otel import GenAITelemetry, Usage, UsageRollupSpanProcessor
from agent_otel import semconv as sc


def _time(operation: Callable[[], None], runs: int) -> tuple[float, float]:
    samples = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        operation()
        samples.append((time.perf_counter_ns() - start) / 1000)
    samples.sort()
    return statistics.median(samples), samples[int(len(samples) * 0.95) - 1]


def measure(runs: int = 5000) -> list[dict[str, object]]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(UsageRollupSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("baseline")
    tel = GenAITelemetry(tracer_provider=provider)
    usage = Usage(input_tokens=1450, output_tokens=60, cache_read_input_tokens=1024)
    agent = tel.start_invocation(sc.Operation.INVOKE_AGENT, "bench")

    def plain() -> None:
        span = tracer.start_span(
            "chat gpt-6.2-sol",
            attributes={
                sc.GEN_AI_OPERATION_NAME: "chat",
                sc.GEN_AI_PROVIDER_NAME: "openai",
                sc.GEN_AI_REQUEST_MODEL: "gpt-6.2-sol",
            },
        )
        span.set_attributes(usage.to_attributes())
        span.end()

    def model_call() -> None:
        span = tel.start_inference("gpt-6.2-sol", "openai", parent=agent)
        tel.end_inference(span, usage=usage, response_model="gpt-6.2-sol")

    def tool_call() -> None:
        tel.end_tool(tel.start_tool("get_weather", call_id="call_1", parent=agent), result="sunny")

    rows = []
    for label, operation in (
        ("plain OpenTelemetry span, same usage attributes", plain),
        ("agent-otel model-call span (usage, cost, roll-up)", model_call),
        ("agent-otel tool span (roll-up)", tool_call),
    ):
        for _ in range(200):  # imports, caches and the pricing lookup settle before the samples count
            operation()
        exporter.clear()
        p50, p95 = _time(operation, runs)
        exporter.clear()
        rows.append({"measurement": label, "runs": runs, "p50_us": round(p50, 1), "p95_us": round(p95, 1)})
    tel.end_invocation(agent)
    provider.shutdown()
    return rows
