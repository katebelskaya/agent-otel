"""A7: exporters write OTLP/JSON lines and reach local fake OTLP collectors over HTTP and gRPC."""

from __future__ import annotations

import json
import threading
from concurrent import futures
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import grpc
import pytest
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2, trace_service_pb2_grpc

import agent_otel
from agent_otel import GenAITelemetry, Usage
from agent_otel import semconv as sc


def emit(provider) -> None:
    tel = GenAITelemetry(tracer_provider=provider)
    agent = tel.start_invocation(sc.Operation.INVOKE_AGENT, "planner")
    call = tel.start_inference("gpt-4o-mini", "openai", parent=agent)
    tel.end_inference(call, usage=Usage(input_tokens=1000, output_tokens=200))
    tel.end_invocation(agent)
    provider.force_flush()


def span_names(request: trace_service_pb2.ExportTraceServiceRequest) -> set[str]:
    return {span.name for rs in request.resource_spans for ss in rs.scope_spans for span in ss.spans}


def test_jsonl_is_otlp_json(tmp_path):
    path = tmp_path / "traces.otlp.jsonl"
    provider = agent_otel.configure(
        "jsonl", jsonl_path=path, set_global=False, batch=False, service_name="demo"
    )
    emit(provider)
    provider.shutdown()

    lines = path.read_text().splitlines()
    assert len(lines) == 2  # one export per finished span with the simple processor
    spans = []
    for line in lines:
        doc = json.loads(line)
        resource = doc["resourceSpans"][0]
        service = {a["key"]: a["value"] for a in resource["resource"]["attributes"]}["service.name"]
        assert service == {"stringValue": "demo"}
        scope_spans = resource["scopeSpans"][0]
        assert scope_spans["scope"]["name"] == "agent_otel"
        assert scope_spans["schemaUrl"] == sc.SCHEMA_URL
        spans.extend(scope_spans["spans"])
    chat = next(s for s in spans if s["name"] == "chat gpt-4o-mini")
    agent = next(s for s in spans if s["name"] == "invoke_agent planner")
    assert len(chat["traceId"]) == 32
    assert int(chat["traceId"], 16)
    assert len(chat["spanId"]) == 16
    assert int(chat["spanId"], 16)
    assert chat["parentSpanId"] == agent["spanId"]
    assert chat["kind"] == 3  # SPAN_KIND_CLIENT
    assert agent["kind"] == 1  # SPAN_KIND_INTERNAL
    attrs = {a["key"]: a["value"] for a in chat["attributes"]}
    assert int(attrs[sc.GEN_AI_USAGE_INPUT_TOKENS]["intValue"]) == 1000
    assert attrs[sc.COST_TOTAL_USD]["doubleValue"] == pytest.approx(0.00027)


class _Collector(BaseHTTPRequestHandler):
    received: ClassVar[list[tuple[dict[str, str], bytes]]] = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).received.append(({k.lower(): v for k, v in self.headers.items()}, body))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.end_headers()
        self.wfile.write(trace_service_pb2.ExportTraceServiceResponse().SerializeToString())

    def log_message(self, *args):
        pass


def test_otlp_http_reaches_a_collector():
    _Collector.received = []
    server = HTTPServer(("127.0.0.1", 0), _Collector)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1/traces"
        provider = agent_otel.configure(
            "otlp-http", endpoint=endpoint, headers={"authorization": "Bearer test-key"}, set_global=False
        )
        emit(provider)
        provider.shutdown()
    finally:
        server.shutdown()
    assert _Collector.received
    headers, body = _Collector.received[0]
    assert headers["authorization"] == "Bearer test-key"
    request = trace_service_pb2.ExportTraceServiceRequest.FromString(body)
    names = set()
    for _, raw in _Collector.received:
        names |= span_names(trace_service_pb2.ExportTraceServiceRequest.FromString(raw))
    assert {"chat gpt-4o-mini", "invoke_agent planner"} <= names
    assert request.resource_spans[0].scope_spans[0].scope.name == "agent_otel"


class _TraceService(trace_service_pb2_grpc.TraceServiceServicer):
    def __init__(self):
        self.requests: list[trace_service_pb2.ExportTraceServiceRequest] = []
        self.metadata: list[dict[str, str]] = []

    def Export(self, request, context):
        self.requests.append(request)
        self.metadata.append(dict(context.invocation_metadata()))
        return trace_service_pb2.ExportTraceServiceResponse()


def test_otlp_grpc_reaches_a_collector():
    service = _TraceService()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    trace_service_pb2_grpc.add_TraceServiceServicer_to_server(service, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        provider = agent_otel.configure(
            "otlp-grpc", endpoint=f"http://127.0.0.1:{port}", headers={"x-team": "agents"}, set_global=False
        )
        emit(provider)
        provider.shutdown()
    finally:
        server.stop(grace=None)
    names = set().union(*(span_names(r) for r in service.requests))
    assert {"chat gpt-4o-mini", "invoke_agent planner"} <= names
    assert service.metadata[0]["x-team"] == "agents"


def test_console_exporter(capsys):
    provider = agent_otel.configure("console", set_global=False, batch=False)
    emit(provider)
    provider.shutdown()
    out = capsys.readouterr().out
    assert '"name": "chat gpt-4o-mini"' in out


def test_exporters_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_OTEL_EXPORTERS", "jsonl, memory")
    provider = agent_otel.configure(jsonl_path=tmp_path / "t.jsonl", set_global=False, batch=False)
    emit(provider)
    assert (tmp_path / "t.jsonl").read_text().strip()
    memory = agent_otel.memory_exporter(provider)
    assert {s.name for s in memory.get_finished_spans()} == {"chat gpt-4o-mini", "invoke_agent planner"}


def test_unknown_exporter_is_an_error():
    with pytest.raises(ValueError, match="zipkin"):
        agent_otel.configure("zipkin", set_global=False)
