# agent-otel: specification

Drop-in OpenTelemetry tracing and cost accounting for agent SDKs. One span model, one cost model, five Python
SDKs and one TypeScript SDK.

Status: v0.1.0. This file is the contract. Code and tests follow it; a change of behavior starts here.

## 1. Scope

In scope:

- A Python package `agent_otel` that turns agent runs from five SDKs into OpenTelemetry spans that follow the
  OpenTelemetry GenAI semantic conventions:
  OpenAI Agents SDK, LangGraph, Google ADK, Claude Agent SDK, Microsoft Agent Framework.
- Spans for runs and workflows, agent invocations, model calls, tool calls and agent transfers (handoffs).
- Token usage and cost on every model-call span, from a YAML pricing table with defaults for current models.
  Agent and workflow spans carry the totals of their subtree.
- Exporters: console, OTLP over gRPC, OTLP over HTTP, and OTLP/JSON lines on disk. Documented backend settings for
  Grafana Tempo, Arize Phoenix and Langfuse.
- Optional GenAI metrics (durations, token counters) and a cost counter.
- A conformance checker that tests spans against the pinned conventions; the tests and the demo use it.
- A TypeScript package with the same span model and cost model for the OpenAI Agents SDK (JS).

Out of scope for v0.1: GenAI events and logs, content upload to external storage, embeddings and retrieval
spans, Microsoft Agent Framework workflows (its agents are in scope), realtime and voice sessions.

## 2. Pinned conventions

| Item | Pin |
|---|---|
| Spec source | `open-telemetry/semantic-conventions-genai`, release `v0.1.0` (2026-11-21) |
| Schema URL on the tracer | `https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev` (from `model/manifest.yaml`) |
| Core conventions it builds on | `open-telemetry/semantic-conventions` `v1.45.0` (`error.type`, `server.*`) |
| Stability | `development` |
| Content capture switch | `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` = `NO_CONTENT` (default), `SPAN_ONLY`, `EVENT_ONLY`, `SPAN_AND_EVENT` |

The GenAI conventions left the core repo in core release v1.42.0; `gen_ai.*` names are defined only in the GenAI
repo now. `src/agent_otel/semconv.py` holds every name this package writes, and `_registry.py` holds the full
attribute list of the pinned release, used by the conformance checker. `scripts/sync_semconv.py` regenerates
`_registry.py` from the pinned tag (needs network; the tests do not).

## 3. Span model

Span names follow the conventions: `{gen_ai.operation.name} {gen_ai.request.model}` for model calls,
`{gen_ai.operation.name} {gen_ai.agent.name}` for invocations, `execute_tool {gen_ai.tool.name}` for tools.

| Operation | `gen_ai.operation.name` | Kind | Required here | Notes |
|---|---|---|---|---|
| Framework entry point | `invoke_runner` | INTERNAL | operation, agent.name | OpenAI Agents `Runner.run`, ADK `Runner.run_async` |
| App-defined workflow | `invoke_workflow` | INTERNAL | operation, agent.name | LangGraph graph, ADK workflow agents |
| In-process agent | `invoke_agent` | INTERNAL | operation, agent.name | model-driven control flow |
| Out-of-process agent | `invoke_agent` | CLIENT | operation, provider, agent.name | Claude Agent SDK: the agent loop runs in the Claude Code CLI process |
| Model call | `chat` or `generate_content` | CLIENT | operation, provider, request.model | `generate_content` for Gemini |
| Tool call | `execute_tool` | INTERNAL | operation, tool.name | `gen_ai.tool.call.id` when the model supplied one |
| Agent transfer | `execute_tool` + transfer refinement | INTERNAL | tool.name, `gen_ai.transfer.mode`, `gen_ai.transfer.target.name` | handoffs, agents-as-tools, sub-agents |

Transfer modes: `pass_control` (the target takes over: OpenAI Agents handoffs, ADK `transfer_to_agent`, LangGraph
`transfer_to_*` tools, Agent Framework `handoff_to_*` tools) and `return_to_caller` (the target answers back:
OpenAI Agents `agent.as_tool`, ADK `AgentTool`, Claude sub-agents through the `Task`/`Agent` tool).

Errors: status `ERROR`, `error.type` set to the exception class name (or the SDK's error code), and the exception
recorded as a span event. Tool errors reported by the SDK as data (Claude `is_error`) use `error.type=tool_error`.

Conversation id: `gen_ai.conversation.id` only when the SDK has one (OpenAI Agents `group_id`, ADK session id,
LangGraph `thread_id`, Claude session id, Agent Framework session id). Never a generated fallback.

### 3.1 Per-SDK mapping

| SDK (tested version) | Hook used | Runner / workflow | Agent | Model call | Tool | Transfer |
|---|---|---|---|---|---|---|
| OpenAI Agents SDK 0.27 | `TracingProcessor` | trace → `invoke_runner {workflow_name}` | agent span | generation / response span | function span | handoff span; function span whose child is an agent span |
| LangGraph 1.3 | LangChain callback handler | root graph run → `invoke_workflow {graph}` | nodes named in `agent_nodes` | chat model run | tool run | tool named `transfer_to_*` or returning a `Command` with `goto` |
| Google ADK 2.16 | `BasePlugin` on the Runner | run callbacks → `invoke_runner {app}` | `LlmAgent`; workflow agents → `invoke_workflow` | model callbacks | tool callbacks | `transfer_to_agent`; `AgentTool` |
| Claude Agent SDK 0.2 | message stream + `PreToolUse`/`PostToolUse` hooks | none | the query → `invoke_agent` (CLIENT) | one span per API message id | `tool_use` → `tool_result` | `Task`/`Agent` tool → nested `invoke_agent` |
| Microsoft Agent Framework 1.27 | agent, chat and function middleware | none | agent middleware | chat middleware | function middleware (call id from the invocation metadata) | functions named `handoff_to_*`; an agent inside a function span |
| OpenAI Agents SDK (JS) 0.23 | `TracingProcessor` (TypeScript) | trace → `invoke_runner` | agent span | generation / response span | function span | handoff span (`transfer_to_<Agent>`, the JS SDK keeps the agent name's case) |

Spans an SDK reports that have no GenAI operation (guardrails) become INTERNAL spans without
`gen_ai.operation.name`. Spans that only group other spans (LangGraph internal runnables, OpenAI task and turn
spans) produce no span; their children attach to the nearest emitted ancestor.

Each tree follows how its SDK runs, so the shapes differ where the SDKs do: ADK runs a sub-agent inside the run of
the agent that transferred to it, so the sub-agent's span is that agent's child; the OpenAI Agents SDK ends one
agent before the next starts, so they are siblings under the runner.

Timing: the Claude Agent SDK runs its loop in another process, so model-call times are observed message arrival
times, and tool times come from the hooks when they are installed (message arrival times otherwise). Its spans are
written when the message stream ends. Agent Framework streams some runs (an agent used as a tool); for those the
agent and chat spans end in the stream's result hook, when the final response and its usage are known.

## 4. Usage and cost

### 4.1 Usage

`Usage` holds the five semconv counts: `input_tokens`, `output_tokens`, `cache_read_input_tokens`,
`cache_write_input_tokens`, `reasoning_output_tokens`. As the conventions require, `input_tokens` includes cache
reads and writes, and `output_tokens` includes reasoning tokens. Normalizers convert each provider's report:

| Source | input_tokens | output_tokens | cache read / write | reasoning |
|---|---|---|---|---|
| OpenAI Chat Completions | `prompt_tokens` | `completion_tokens` | `prompt_tokens_details.cached_tokens` / `cache_write_tokens` | `completion_tokens_details.reasoning_tokens` |
| OpenAI Responses / Agents SDK | `input_tokens` | `output_tokens` | `input_tokens_details.cached_tokens` / `cache_write_tokens` | `output_tokens_details.reasoning_tokens` |
| Anthropic | `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` | `output_tokens` | `cache_read_input_tokens` / `cache_creation_input_tokens` | not reported |
| Gemini | `prompt_token_count + tool_use_prompt_token_count` | `candidates_token_count + thoughts_token_count` | `cached_content_token_count` / not reported | `thoughts_token_count` |
| LangChain `usage_metadata` | `input_tokens` | `output_tokens` | `input_token_details.cache_read` / `cache_creation` | `output_token_details.reasoning` |
| Agent Framework `UsageDetails` | `input_token_count` | `output_token_count` | `cache_read_input_token_count` / `cache_creation_input_token_count` | `reasoning_output_token_count` |

### 4.2 Cost

For one model call with normalized usage `u` and the price set `p` (USD per 1M tokens):

```
uncached_input = max(u.input - u.cache_read - u.cache_write, 0)
cost = (uncached_input * p.input + u.cache_read * p.cache_read + u.cache_write * p.cache_write
        + u.output * p.output) / 1_000_000
```

- `p.cache_read` and `p.cache_write` fall back to `p.input` when the table has no value.
- Reasoning tokens are billed as output (they are inside `u.output`).
- Long-context tier: when `u.input` is above the tier's `above_input_tokens`, every token of that call uses the
  tier's prices (fields the tier omits keep the base price).
- Dated prices: a model may carry a `schedule`; the call's start date picks the latest entry whose `from` date is
  on or before it.
- Arithmetic is `Decimal`; span attributes are floats rounded to 10 decimal places.

Attributes (not part of the conventions, so they live under the package's own namespace):

| Attribute | Where | Meaning |
|---|---|---|
| `agent_otel.cost.total_usd` | model calls; invocations (subtree sum) | total cost |
| `agent_otel.cost.input_usd`, `.output_usd`, `.cache_read_usd`, `.cache_write_usd` | model calls | breakdown |
| `agent_otel.pricing.key` | model calls | the pricing-table entry used |
| `agent_otel.pricing.status` | model calls | `priced`, `unknown_model` or `no_usage` |
| `agent_otel.cost.reported_usd` | Claude invocation | the cost the SDK itself reports, for comparison |
| `agent_otel.inference.count`, `agent_otel.tool.count` | invocations | calls in the subtree |

Invocation spans also get `gen_ai.usage.*` totals for their subtree, as the conventions recommend for
`invoke_agent`. Totals for a trace are the sum over model-call spans only (the conventions warn that the same
tokens appear on agent and inference spans). Opt-in aliases (`cost_attribute_aliases`) copy the total to extra
names, for example `gen_ai.usage.cost`, which Langfuse reads but which is not in the registry.

### 4.3 Pricing table

`src/agent_otel/data/pricing.yaml`, USD per 1M tokens, standard tier, read from the provider pages on 2026-12-11
(sources and dates in the file and in `DATA.md`). Override or extend it with `PricingTable.from_yaml(path)`,
`PricingTable.merged(...)` or `AGENT_OTEL_PRICING_FILE`.

Model-name matching: lower-case; strip path and router prefixes (`models/`, `openai/`, `anthropic/`, `google/`,
`gemini/`, `vertex_ai/`, `bedrock/`, `azure/`); strip Bedrock profile and vendor prefixes (`global.`, `us.`,
`eu.`, `apac.`, ... then `anthropic.`); strip Bedrock `-v1:0` and Vertex `@date` suffixes. Then an exact key or
alias wins; otherwise the longest key that the name starts with, when the rest is a date or version suffix
(`-20251001`, `-2025-10-01`, `-001`, `-latest`). Anything else is `unknown_model`: no cost, never a guess.

## 5. Content capture

Off by default. `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` (case-insensitive) or `capture_content=`:
`SPAN_ONLY` and `SPAN_AND_EVENT` record `gen_ai.system_instructions`, `gen_ai.input.messages`,
`gen_ai.output.messages`, `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result` on spans as structured
AnyValue attributes that follow the spec's JSON schemas (`role`, `parts` with `text`, `tool_call`,
`tool_call_response`, `finish_reason`). `EVENT_ONLY` records nothing in v0.1 (events are out of scope). An invalid
value means `NO_CONTENT`. `max_content_chars` truncates text parts and keeps the structure.

## 6. Exporters and setup

`agent_otel.configure(exporters=..., service_name=..., endpoint=..., headers=..., jsonl_path=...)` builds a
`TracerProvider` with the roll-up processor and the chosen exporters, and can set it as the global provider.

| Name | Exporter | Notes |
|---|---|---|
| `console` | SDK `ConsoleSpanExporter` | JSON per span |
| `otlp-grpc` | `OTLPSpanExporter` (gRPC) | default `localhost:4317`; honors `OTEL_EXPORTER_OTLP_*` |
| `otlp-http` | `OTLPSpanExporter` (HTTP/protobuf) | default `http://localhost:4318/v1/traces`; honors `OTEL_EXPORTER_OTLP_*` |
| `jsonl` | `OTLPJsonLinesExporter` | one `ExportTraceServiceRequest` per line in OTLP/JSON (hex ids, integer enums); the Collector's `otlpjsonfile` receiver can replay it |
| `memory` | `InMemorySpanExporter` | tests |

`docs/backends.md` gives settings for Grafana Tempo, Arize Phoenix, Langfuse and Jaeger.
`deploy/docker-compose.yml` starts Jaeger and Phoenix locally (optional; not needed for tests or the demo).

## 7. Metrics (optional)

With a `MeterProvider`, the core records: `gen_ai.client.inference.duration` (histogram, s),
`gen_ai.client.inference.usage.input_tokens`, `.output_tokens`, `.cache_read.input_tokens`,
`.cache_write.input_tokens`, `.reasoning.output_tokens` (counters, `{token}`), `gen_ai.invoke_agent.duration`
(in-process invocations), `gen_ai.client.invoke_agent.duration` (out-of-process agents) and
`gen_ai.execute_tool.duration` (histograms, s, with the spec's bucket advice), and `agent_otel.cost` (counter,
`{USD}`), each with `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model` and `error.type` where
they apply.

## 8. Conformance checker

`agent_otel.conformance.check_spans(spans, capture_content=False)` returns findings for:

1. C1: a `gen_ai.operation.name` value outside the pinned list.
2. C2: a model-call span without `gen_ai.provider.name` or `gen_ai.request.model`, a kind other than CLIENT or
   INTERNAL, or a name other than `{operation} {model}`.
3. C3: an invocation span without `gen_ai.agent.name`, with the wrong name, or with the wrong kind for its
   operation.
4. C4: a tool span without `gen_ai.tool.name`, with the wrong name, or with a transfer mode outside the enum or a
   transfer without a target.
5. C5: token counts that are negative, not integers, or inconsistent (`input < cache_read + cache_write`,
   `output < reasoning`).
6. C6: an error status without `error.type`.
7. C7: a `gen_ai.*` attribute name that is not in the pinned registry.
8. C8: content attributes present while capture is off.
9. C9: a `gen_ai.provider.name` outside the pinned list (warning: custom values are allowed).

## 9. Public API (Python)

```python
import agent_otel
from agent_otel import GenAITelemetry, Usage, PricingTable, configure
from agent_otel.integrations.openai_agents import instrument_openai_agents
from agent_otel.integrations.langgraph import AgentOtelCallbackHandler
from agent_otel.integrations.google_adk import AgentOtelPlugin
from agent_otel.integrations.claude_agent_sdk import ClaudeAgentTracer
from agent_otel.integrations.agent_framework import agent_otel_middleware
```

`GenAITelemetry` is also the manual API for a custom agent loop: context managers `invocation()`,
`inference()` and `tool()`, plus `start_*`/`end_*` methods for callback-style code.

## 10. TypeScript package (`js/`)

`agent-otel` for Node 20+: `OtelTracingProcessor` for `@openai/agents-core`, the same span names, attributes,
cost attributes and default prices (generated from the YAML by `scripts/gen_ts_pricing.py`; a test fails when the
two drift).

## 11. Acceptance tests

Every SDK test runs the real SDK offline with a scripted model provider and collects spans in memory.

| ID | Test |
|---|---|
| A1 | Cost math: plain, cached, cache-write, reasoning, long-context tier, dated schedule, unknown model, fallback prices |
| A2 | Model-name matching: dated ids, Bedrock and Vertex ids, router prefixes, no false prefix match (`gpt-4o` vs `gpt-4o-mini`) |
| A3 | Usage normalizers for each provider format in 4.1 |
| A4 | Core API: names, kinds, attributes, errors and schema URL for each operation; transfer refinement |
| A5 | Roll-up: invocation spans carry subtree usage, cost and counts; nested agents do not double count |
| A6 | Content capture: off by default; on with `SPAN_ONLY`; invalid value means off; truncation keeps structure |
| A7 | Exporters: JSON lines parse as OTLP/JSON; OTLP HTTP and gRPC reach a local collector and decode |
| A8 | Metrics: duration histograms, token counters and cost counter recorded with the right attributes |
| A9 | OpenAI Agents SDK: triage hands off to a planner that calls two tools; agent-as-tool; tool error |
| A10 | LangGraph: two-agent graph with a `transfer_to_*` tool; usage from `usage_metadata`; tool error |
| A11 | Google ADK: root agent transfers to a sub-agent that calls tools; `generate_content` spans; AgentTool |
| A12 | Claude Agent SDK: scripted CLI transport; split assistant messages share one model span; sub-agent through `Task`; hooks timing |
| A13 | Agent Framework: agent with tools through middleware; `handoff_to_*` function as transfer |
| A14 | Conformance: every SDK test's spans give zero findings; seeded bad spans give the expected findings |
| A15 | Demo smoke: `make demo` writes traces and the results table for every SDK |
| A16 | TypeScript: processor builds the same tree for a scripted OpenAI Agents JS run; prices match the YAML |

The scripted providers are part of `agent_otel.testing`: a scripted Chat Completions endpoint on `httpx.MockTransport`
(JSON and server-sent events) for the SDKs built on the `openai` client, a scripted LangChain chat model, a
scripted ADK `BaseLlm`, and a scripted Claude Code CLI `Transport` that speaks the stream-json and control protocol.

## 12. Boundaries

- Costs use list prices on the read date; negotiated prices go in your own price file (`AGENT_OTEL_PRICING_FILE`).
- The Claude Agent SDK runs its loop in another process, so its model-call spans take their start times from the
  message stream.
- Roll-up adds a child's totals to its parent when the child ends before it, which holds for every SDK covered here.
- The GenAI semantic conventions are in development status; the pin above is the contract.
