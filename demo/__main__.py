"""Run the scripted "weekend trip" workflow on every SDK and report what the traces contain.

    make demo                  # or: uv run python -m demo
    uv run python -m demo --only langgraph

Writes to out/: traces/<sdk>.otlp.jsonl (OTLP/JSON, one export request per line), trees/<sdk>.txt,
results.md and results.csv. Everything runs offline against scripted model providers.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import importlib.metadata
import json
import logging
import platform
import shutil
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

from agent_otel import GenAITelemetry, OTLPJsonLinesExporter, UsageRollupSpanProcessor, render_tree
from agent_otel import semconv as sc
from agent_otel.conformance import check_spans, summarize

from . import overhead
from .scenarios import SCENARIOS, Scenario

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"


def summary(spans: Sequence[ReadableSpan]) -> dict[str, Any]:
    def op(span: ReadableSpan) -> Any:
        return (span.attributes or {}).get(sc.GEN_AI_OPERATION_NAME)

    calls = [s for s in spans if op(s) in sc.INFERENCE_OPERATIONS]
    tools = [s for s in spans if op(s) == sc.Operation.EXECUTE_TOOL]

    def total(key: str) -> int:
        return sum(int((s.attributes or {}).get(key, 0)) for s in calls)

    findings = check_spans(spans)
    return {
        "spans": len(spans),
        "agents": sum(1 for s in spans if op(s) == sc.Operation.INVOKE_AGENT),
        "model_calls": len(calls),
        "tools": len(tools),
        "transfers": sum(1 for s in tools if sc.GEN_AI_TRANSFER_MODE in (s.attributes or {})),
        "input_tokens": total(sc.GEN_AI_USAGE_INPUT_TOKENS),
        "cached_tokens": total(sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS),
        "output_tokens": total(sc.GEN_AI_USAGE_OUTPUT_TOKENS),
        "cost_usd": round(sum(float((s.attributes or {}).get(sc.COST_TOTAL_USD, 0.0)) for s in calls), 6),
        "priced_calls": sum(1 for s in calls if (s.attributes or {}).get(sc.PRICING_STATUS) == "priced"),
        "findings": len(findings),
        "finding_summary": summarize(findings),
        "finding_lines": [str(f) for f in findings],
    }


def run_python(scenario: Scenario, quiet: bool) -> dict[str, Any]:
    provider = TracerProvider(resource=Resource.create({"service.name": f"weekend-trip-{scenario.key}"}))
    provider.add_span_processor(UsageRollupSpanProcessor())
    memory = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    trace_file = OUT / "traces" / f"{scenario.key}.otlp.jsonl"
    trace_file.unlink(missing_ok=True)
    provider.add_span_processor(SimpleSpanProcessor(OTLPJsonLinesExporter(trace_file)))
    telemetry = GenAITelemetry(tracer_provider=provider)

    started = time.perf_counter()
    asyncio.run(scenario.run(telemetry))
    elapsed = time.perf_counter() - started
    provider.force_flush()
    spans = list(memory.get_finished_spans())
    provider.shutdown()

    tree = render_tree(spans)
    (OUT / "trees").mkdir(parents=True, exist_ok=True)
    (OUT / "trees" / f"{scenario.key}.txt").write_text(tree + "\n", encoding="utf-8")
    if not quiet:
        print(f"\n== {scenario.sdk} ({scenario.hook}) ==\n{tree}")
    return {
        "sdk": scenario.sdk,
        "version": importlib.metadata.version(scenario.package),
        "hook": scenario.hook,
        "seconds": round(elapsed, 3),
        **summary(spans),
    }


def _readable(item: dict[str, Any]) -> ReadableSpan:
    trace_id = int(item["traceId"], 16)
    context = SpanContext(trace_id, int(item["spanId"], 16), is_remote=False, trace_flags=TraceFlags(1))
    parent = None
    if item.get("parentSpanId"):
        parent = SpanContext(trace_id, int(item["parentSpanId"], 16), is_remote=False)
    code = StatusCode.ERROR if item["status"]["code"] == 2 else StatusCode.UNSET
    return ReadableSpan(
        name=item["name"],
        context=context,
        parent=parent,
        kind=SpanKind(item["kind"]),
        attributes=item["attributes"],
        status=Status(code),
        start_time=int(item["startTime"]),
        end_time=int(item["endTime"]),
    )


def run_typescript(quiet: bool) -> dict[str, Any] | None:
    """The TypeScript package's demo, when Node and its packages are installed; its spans are checked here."""
    node = shutil.which("node")
    if node is None or not (ROOT / "js" / "node_modules").exists():
        print("\n(skipping the TypeScript demo: run `make js-install` with Node 22.18 or later)")
        return None
    out_file = OUT / "traces" / "openai-agents-js.spans.json"
    started = time.perf_counter()
    subprocess.run(
        [node, "demo.ts", str(out_file)], cwd=ROOT / "js", check=True, capture_output=True, text=True
    )
    elapsed = time.perf_counter() - started
    data = json.loads(out_file.read_text(encoding="utf-8"))
    spans = [_readable(item) for item in data["spans"]]
    tree = render_tree(spans)
    (OUT / "trees" / "openai-agents-js.txt").write_text(tree + "\n", encoding="utf-8")
    if not quiet:
        print(f"\n== OpenAI Agents SDK, JavaScript (TracingProcessor) ==\n{tree}")
    return {
        "sdk": "OpenAI Agents SDK (JS)",
        "version": data["sdkVersion"],
        "hook": "TracingProcessor (TS)",
        "seconds": round(elapsed, 3),
        **summary(spans),
    }


COLUMNS = (
    ("sdk", "SDK"),
    ("version", "Version"),
    ("hook", "Hook"),
    ("spans", "Spans"),
    ("agents", "Agents"),
    ("model_calls", "Model calls"),
    ("tools", "Tool calls"),
    ("transfers", "Transfers"),
    ("input_tokens", "Input tokens"),
    ("cached_tokens", "Cached"),
    ("output_tokens", "Output tokens"),
    ("cost_usd", "Cost (USD)"),
    ("finding_summary", "Semconv check"),
)


def write_results(rows: list[dict[str, Any]], timing: list[dict[str, Any]]) -> str:
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"Run: {stamp}, Python {platform.python_version()}, {platform.system()} {platform.machine()}. "
        "Providers are scripted at the transport boundary; costs come from the default price table.",
        "",
        "| " + " | ".join(title for _, title in COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    for row in rows:
        cells = [f"{row[key]:.6f}" if key == "cost_usd" else str(row[key]) for key, _ in COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "| Overhead per span (this machine) | Runs | p50 (us) | p95 (us) |",
        "|---|---|---|---|",
    ]
    lines += [f"| {t['measurement']} | {t['runs']} | {t['p50_us']} | {t['p95_us']} |" for t in timing]
    text = "\n".join(lines) + "\n"
    (OUT / "results.md").write_text(text, encoding="utf-8")
    with (OUT / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[key for key, _ in COLUMNS] + ["seconds", "mode"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {**{key: row[key] for key, _ in COLUMNS}, "seconds": row["seconds"], "mode": "scripted"}
            )
    return text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", choices=[s.key for s in SCENARIOS] + ["js"], help="run one SDK")
    parser.add_argument("--quiet", action="store_true", help="print only the results table")
    parser.add_argument("--runs", type=int, default=5000, help="iterations for the overhead measurement")
    parser.add_argument("--out", type=Path, default=ROOT / "out", help="output folder (default: out/)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)  # the SDKs' own advice and warnings are not part of the demo

    global OUT
    OUT = args.out.resolve()
    (OUT / "traces").mkdir(parents=True, exist_ok=True)
    rows = [run_python(s, args.quiet) for s in SCENARIOS if args.only in (None, s.key)]
    if args.only in (None, "js"):
        js_row = run_typescript(args.quiet)
        if js_row:
            rows.append(js_row)
    timing = overhead.measure(args.runs)
    table = write_results(rows, timing)
    print("\n" + table)
    failures = [line for row in rows for line in row["finding_lines"] if "[C9 warning]" not in line]
    for line in failures:
        print(line)
    print(f"traces: {OUT / 'traces'}  trees: {OUT / 'trees'}  results: {OUT / 'results.md'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
