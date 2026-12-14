# Sending agent-otel traces to a backend

agent-otel writes standard OTLP, so any OTLP backend works. The settings below follow each project's documentation
as of 2026-12-11; the exporter tests decode OTLP from local collectors (`tests/test_exporters.py`), and the demo
writes OTLP/JSON files.

Every OTLP exporter reads the standard variables when `configure()` gets no `endpoint` or `headers`:
`OTEL_EXPORTER_OTLP_ENDPOINT` (base URL; the HTTP exporter adds `/v1/traces`),
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (full URL, used as given), `OTEL_EXPORTER_OTLP_HEADERS` and
`OTEL_EXPORTER_OTLP_PROTOCOL`.

```python
import agent_otel

provider = agent_otel.configure("otlp-http", service_name="trip-planner")  # endpoint and headers from the env
telemetry = agent_otel.GenAITelemetry(tracer_provider=provider)
```

## Grafana Tempo and Grafana Cloud

| Setting | Value |
|---|---|
| Tempo OTLP gRPC | port 4317 (default receiver) |
| Tempo OTLP HTTP | port 4318, once the HTTP receiver is configured |
| Binding | since Tempo 2.7 the receivers bind to `localhost`; in Docker or Kubernetes set `endpoint: "0.0.0.0:4317"` |
| Grafana Cloud endpoint | `https://otlp-gateway-<region>.grafana.net/otlp` (copy the real host from the stack's OpenTelemetry tile) |
| Grafana Cloud auth | `Authorization: Basic ...`, generated in the same tile; in Python env vars write `Basic%20` instead of `Basic ` |

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT="https://otlp-gateway-<region>.grafana.net/otlp"
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic%20<token from the tile>"
export AGENT_OTEL_EXPORTERS=otlp-http
```

Useful TraceQL: expensive model calls, and failed tool calls.

```
{ span.gen_ai.operation.name = "chat" && span.agent_otel.cost.total_usd > 0.01 }
{ span.gen_ai.operation.name = "execute_tool" && status = error }
```

## Arize Phoenix

| Setting | Value |
|---|---|
| Docker image | `arizephoenix/phoenix` (pin a version in production) |
| OTLP HTTP | `http://<host>:6006/v1/traces` (same port as the UI) |
| OTLP gRPC | port 4317 |
| Auth (when enabled) | `authorization: Bearer <system or user key>`; keep the header name lower case for gRPC |

```bash
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="http://localhost:6006/v1/traces"
export OTEL_EXPORTER_OTLP_HEADERS="authorization=Bearer <key>"   # only when auth is on
export AGENT_OTEL_EXPORTERS=otlp-http
```

Phoenix accepts spans with `gen_ai.*` attributes over OTLP; its UI is built around the OpenInference attributes. Phoenix's Python helper selects a
project with `PHOENIX_PROJECT`.

## Langfuse

| Setting | Value |
|---|---|
| EU cloud | `https://cloud.langfuse.com/api/public/otel` |
| US cloud | `https://us.cloud.langfuse.com/api/public/otel` |
| Self-hosted (v3.22.0 or later) | `http://localhost:3000/api/public/otel` |
| Protocols | OTLP over HTTP (protobuf or JSON); gRPC is not accepted |
| Auth | `Authorization=Bearer <secret key>,langfuse-project-id=<project id>,x-langfuse-ingestion-version=4` |

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT="https://cloud.langfuse.com/api/public/otel"
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Bearer sk-lf-...,langfuse-project-id=<project id>,x-langfuse-ingestion-version=4"
export AGENT_OTEL_EXPORTERS=otlp-http
```

Langfuse maps `gen_ai.request.model`, `gen_ai.response.model` and `gen_ai.usage.*` onto its observations and
prices them with its own model table. To show agent-otel's cost instead, copy it to the attribute Langfuse reads
as the total cost. That name is not in the OpenTelemetry registry, so it is opt-in:

```python
telemetry = agent_otel.GenAITelemetry(tracer_provider=provider, cost_attribute_aliases=["gen_ai.usage.cost"])
```

## Jaeger

| Setting | Value |
|---|---|
| Docker image | `cr.jaegertracing.io/jaegertracing/jaeger:2.23.0` |
| UI | `http://localhost:16686` |
| OTLP gRPC / HTTP | 4317 / 4318 (`/v1/traces`) |

`deploy/docker-compose.yml` starts Jaeger and Phoenix side by side.

## Replaying the demo's traces

The demo writes `out/traces/*.otlp.jsonl`, one OTLP/JSON `ExportTraceServiceRequest` per line. The OpenTelemetry
Collector (contrib build) replays such files with its `otlpjsonfile` receiver; `deploy/otelcol-replay.yaml` sends
them to the Jaeger service from the compose file:

```bash
docker compose -f deploy/docker-compose.yml --profile replay up
```
