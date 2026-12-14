# agent-otel

Drop-in OpenTelemetry tracing and cost accounting for agent SDKs.

Every agent SDK reports its work in its own shape, and none of them puts a price on a span. Teams that run agents
on more than one SDK get traces they cannot compare and model bills they cannot trace back to an agent, a tool
call or a handoff.

agent-otel gives five Python SDKs and the OpenAI Agents SDK for TypeScript one span model, taken from the
OpenTelemetry GenAI semantic conventions (pinned to `semantic-conventions-genai` v0.1.0). It puts token usage and
cost on every model call and subtree totals on every agent, and sends the spans to any OTLP backend. On the
same multi-agent workflow, every SDK's trace passes all nine conformance rules, costs match to the token in Python
and TypeScript, and the instrumentation adds 34 microseconds to a model call.

| SDK | How agent-otel hooks in |
|---|---|
| OpenAI Agents SDK | `TracingProcessor` |
| LangGraph | LangChain callback handler |
| Google ADK | `Runner` plugin |
| Claude Agent SDK | message stream, plus `PreToolUse` / `PostToolUse` hooks for tool timing |
| Microsoft Agent Framework | agent, chat and function middleware |
| OpenAI Agents SDK (JS) | `TracingProcessor` in the TypeScript package (`js/`) |

## Architecture

```mermaid
flowchart LR
  subgraph SDKs["Agent SDKs and their hooks"]
    OA["OpenAI Agents SDK<br/>TracingProcessor"]
    LG["LangGraph<br/>callback handler"]
    ADK["Google ADK<br/>Runner plugin"]
    CL["Claude Agent SDK<br/>stream + hooks"]
    MAF["Agent Framework<br/>middleware"]
  end
  subgraph Core["agent_otel (Python)"]
    T["GenAITelemetry<br/>gen_ai.* spans"]
    U["Usage normalizers"]
    P["PricingTable<br/>pricing.yaml"]
    R["UsageRollupSpanProcessor<br/>subtree totals"]
  end
  subgraph TS["agent-otel (TypeScript)"]
    JS["OtelTracingProcessor<br/>OpenAI Agents SDK JS"]
    JR["UsageRollupSpanProcessor"]
  end
  subgraph Out["Exporters"]
    CON["console"]
    GRPC["OTLP gRPC"]
    HTTP["OTLP HTTP"]
    JL["OTLP/JSON lines"]
  end
  OA & LG & ADK & CL & MAF --> T
  U --> T
  P --> T
  P -. generated price table .-> JS
  T --> R --> CON & GRPC & HTTP & JL
  JS --> JR --> GRPC & HTTP
  GRPC & HTTP --> B["Tempo, Phoenix,<br/>Langfuse, Jaeger"]
  JL -. Collector replay .-> B
  C["Conformance checker<br/>rules C1 to C9"] -. checks every test and demo run .-> R
```

The span model (full contract in [SPEC.md](SPEC.md)):

| Operation | Span name | Kind |
|---|---|---|
| framework entry point | `invoke_runner {name}` | INTERNAL |
| app-defined workflow (LangGraph graph, ADK workflow agent) | `invoke_workflow {name}` | INTERNAL |
| agent in this process | `invoke_agent {name}` | INTERNAL |
| agent in another process (Claude Code CLI) | `invoke_agent {name}` | CLIENT |
| model call | `chat {model}` or `generate_content {model}` | CLIENT |
| tool call | `execute_tool {tool}` | INTERNAL |
| handoff, agent as a tool, sub-agent | `execute_tool {tool}` with `gen_ai.transfer.mode` and `gen_ai.transfer.target.name` | INTERNAL |

Model-call spans carry `gen_ai.usage.*` (input counts include cache reads and writes, output counts include
reasoning tokens, as the conventions require) and `agent_otel.cost.*`. Invocation spans carry the totals of their
subtree. The conventions define no cost attributes, so agent-otel adds them under its own `agent_otel.` namespace.

## Results

From `make demo` on 2026-12-12 (Python 3.12.16, Linux x86_64, 20 CPU cores). The same "weekend trip" workflow runs
on every SDK: a triage step hands the request to a planner, the planner checks a forecast and a list of events,
may ask a helper agent, and answers. Providers are scripted at the transport boundary, so each SDK runs its own
code and every machine gets the same table; costs come from the default price table (list prices read on
2026-12-11).

| SDK | Version | Hook | Spans | Agents | Model calls | Tool calls | Transfers | Input tokens | Cached | Output tokens | Cost (USD) | Semconv check |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OpenAI Agents SDK | 0.27.0 | TracingProcessor | 12 | 3 | 4 | 4 | 2 | 4200 | 2432 | 288 | 0.004322 | 0 findings |
| LangGraph | 1.3.2 | callback handler | 9 | 2 | 3 | 3 | 1 | 3790 | 2304 | 222 | 0.001946 | 0 findings |
| Google ADK | 2.16.1 | Runner plugin | 12 | 3 | 4 | 4 | 2 | 4190 | 2304 | 432 | 0.005439 | 0 findings |
| Claude Agent SDK | 0.2.192 | stream + hooks | 10 | 2 | 5 | 3 | 1 | 8624 | 6250 | 350 | 0.004909 | 0 findings |
| Microsoft Agent Framework | 1.27.0 | middleware | 8 | 2 | 3 | 3 | 1 | 3200 | 2304 | 240 | 0.004629 | 0 findings |
| OpenAI Agents SDK (JS) | 0.23.2 | TracingProcessor (TS) | 9 | 2 | 3 | 3 | 1 | 3960 | 2432 | 266 | 0.004287 | 0 findings |

What the instrumentation costs, measured on the same machine (5,000 runs each, in-memory pipeline):

| Overhead per span | p50 (us) | p95 (us) |
|---|---|---|
| plain OpenTelemetry span with the same usage attributes | 25.1 | 45.7 |
| agent-otel model-call span (usage, pricing, cost, roll-up) | 58.7 | 115.3 |
| agent-otel tool span (roll-up) | 31.8 | 57.3 |

So agent-otel adds 34 microseconds (p50) to a model call that takes hundreds of milliseconds.

One of the trees the demo prints (Claude Agent SDK, with a sub-agent run through the `Task` tool):

```
invoke_agent trip-planner  [client]  in=8624 out=350 cached=6250  $0.004909
├─ chat claude-sonnet-5-5  [client]  in=2124 out=85 cached=1800  $0.001828
├─ execute_tool get_weather
├─ chat claude-sonnet-5-5  [client]  in=2190 out=60 cached=2150  $0.000895
├─ execute_tool Task  -> event-scout (return_to_caller)
│  └─ invoke_agent event-scout  in=1890 out=55  $0.000217
│     ├─ chat claude-haiku-5-5  [client]  in=900 out=30  $0.000105
│     ├─ execute_tool list_events
│     └─ chat claude-haiku-5-5  [client]  in=990 out=25  $0.000111
└─ chat claude-sonnet-5-5  [client]  in=2420 out=150 cached=2300  $0.001970
```

`make demo` also writes every trace as OTLP/JSON (`out/traces/*.otlp.jsonl`), the trees (`out/trees/`) and the
table above (`out/results.md`, `out/results.csv`).

## Run it

Needs [uv](https://docs.astral.sh/uv/) and, for the TypeScript package, Node 22.18 or later. No keys, no accounts,
no network after the install.

```bash
uv sync --all-extras        # the package, the five SDKs and the dev tools
make js-install             # the TypeScript package's dependencies (optional)
make test                   # 107 Python tests, offline
make js-test                # 4 TypeScript tests
make demo                   # the workflow on every SDK, the results table
make check                  # lint, test, demo and js-test: the gate every commit passes
```

The development workflow, the conventions and the steps for adding an SDK are in
[CONTRIBUTING.md](CONTRIBUTING.md).

## Use it

```python
import agent_otel

provider = agent_otel.configure("otlp-http", service_name="trip-planner")   # or console, otlp-grpc, jsonl
telemetry = agent_otel.GenAITelemetry(tracer_provider=provider)
```

Then one line per SDK:

```python
# OpenAI Agents SDK: replaces the SDK's default exporter with agent-otel
from agent_otel.integrations.openai_agents import instrument_openai_agents
instrument_openai_agents(telemetry)

# LangGraph: name the nodes that are agents
from agent_otel.integrations.langgraph import AgentOtelCallbackHandler
graph.invoke(inputs, config={"callbacks": [AgentOtelCallbackHandler(telemetry, agent_nodes={"triage", "planner"})]})

# Google ADK
from agent_otel.integrations.google_adk import AgentOtelPlugin
runner = InMemoryRunner(agent=root_agent, app_name="trip", plugins=[AgentOtelPlugin(telemetry)])

# Claude Agent SDK
from agent_otel.integrations.claude_agent_sdk import ClaudeAgentTracer
tracer = ClaudeAgentTracer(telemetry, agent_name="trip-planner")
async for message in tracer.trace(query(prompt=prompt, options=tracer.with_hooks(options))):
    ...

# Microsoft Agent Framework
from agent_otel.integrations.agent_framework import agent_otel_middleware
agent = Agent(client=client, name="planner", tools=tools, middleware=agent_otel_middleware(telemetry))
```

A custom agent loop uses the same API directly:

```python
with telemetry.invocation("invoke_agent", "planner"):
    with telemetry.inference("gpt-6.2-sol", "openai") as call:
        response = client.chat.completions.create(...)
        call.record(usage=agent_otel.Usage.from_openai_chat(response.usage), response_model=response.model)
    with telemetry.tool("get_weather", call_id="call_1"):
        ...
```

TypeScript:

```ts
import { setTraceProcessors } from "@openai/agents";
import { OtelTracingProcessor } from "agent-otel";

setTraceProcessors([new OtelTracingProcessor({ tracerProvider })]);
```

Settings that matter:

| Setting | Effect |
|---|---|
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` | `NO_CONTENT` (default), `SPAN_ONLY`, `SPAN_AND_EVENT`: record prompts, completions and tool arguments as structured attributes |
| `AGENT_OTEL_PRICING_FILE` | your own prices, merged over the defaults |
| `AGENT_OTEL_EXPORTERS` | exporter names for `configure()` when none are passed |
| `OTEL_EXPORTER_OTLP_*` | endpoint, headers and protocol of the OTLP exporters |

Backend settings for Grafana Tempo, Arize Phoenix, Langfuse and Jaeger are in [docs/backends.md](docs/backends.md);
`deploy/docker-compose.yml` starts Jaeger and Phoenix locally.

## How it is evaluated

- **Real SDK code, scripted providers.** Each SDK test runs the SDK's own code offline, with the provider
  scripted at its boundary: a scripted Chat Completions endpoint on `httpx.MockTransport`, with JSON and server-sent events (the
  OpenAI Agents SDK and Agent Framework run their real `openai`-based clients against it); a scripted LangChain
  chat model; a scripted ADK `BaseLlm`; and a scripted Claude Code CLI `Transport` that speaks the stream-json and
  control protocol, so the Claude SDK's handshake, parser and hook callbacks run for real. The scripted providers ship in
  `agent_otel.testing` for your own tests.
- **Span trees and attributes.** 14 SDK tests assert the exact tree, the transfer refinement, call ids, usage
  and cost; they cover handoffs, agents used as tools, sub-agents, failing tools and streamed runs.
- **Conformance.** `agent_otel.conformance.check_spans` tests spans against nine rules from the pinned
  conventions (operation names, span names and kinds, required attributes, token consistency, `error.type`,
  unknown `gen_ai.*` names, content captured while off, custom providers). Every SDK test and every demo run must
  give zero findings; a seeded test makes each rule fire. The demo runs the same checker on the TypeScript
  package's spans.
- **Cost math.** Exact `Decimal` tests for cached and cache-write tokens, reasoning tokens, long-context tiers,
  dated price changes and unknown models; 25 model-name cases, including Bedrock and Vertex ids, that must
  resolve without guessing. The TypeScript package must reproduce 12 costs computed by the Python package.
- **Exporters.** OTLP over HTTP and gRPC reach local collectors and are decoded back; the JSON-lines file is
  checked as OTLP/JSON.
- **CI.** `.github/workflows/ci.yml` runs lint, the tests, a demo run and the TypeScript tests on every push. Its
  `backends` job starts Jaeger and Phoenix from `deploy/docker-compose.yml` and replays the demo's traces into Jaeger.

## Roadmap

- Nightly contract tests against each live provider and SDK release, so a changed hook or usage format is
  caught within a day.
- Backend smoke tests in CI for Tempo and Langfuse, next to the Jaeger and Phoenix job, and ready-made Grafana
  dashboards for cost by agent, model and tool.
- A price table refreshed from the providers' pages and reconciled against their billing exports.
- Content offload to external storage with redaction hooks, and sampling that keeps every failed or expensive
  trace.
- GenAI events, streaming latency metrics, and releases on PyPI and npm tied to the conventions' versions.

## Repository layout

```
src/agent_otel/          core: semconv names, usage, pricing, spans, roll-up, exporters, conformance, test providers
src/agent_otel/integrations/   one module per SDK
src/agent_otel/data/pricing.yaml   default prices with sources and read dates
js/                      TypeScript package for the OpenAI Agents SDK (JS)
demo/                    the workflow on every SDK and the results table
tests/                   acceptance tests A1 to A16 (SPEC.md, section 11)
docs/backends.md         Tempo, Phoenix, Langfuse and Jaeger settings
deploy/                  optional docker-compose for Jaeger and Phoenix, Collector replay config
examples/                a live run with your own keys
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [DATA.md](DATA.md).
