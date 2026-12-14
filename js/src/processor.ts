// OpenAI Agents SDK (JS): a TracingProcessor that turns the SDK's trace into GenAI spans, with the same
// mapping as the Python package: trace -> invoke_runner, agent -> invoke_agent, generation and response ->
// chat {model}, function -> execute_tool, handoff -> execute_tool transfer_to_* (pass_control), and an agent
// inside a function span -> a return_to_caller transfer. Task, turn and custom spans produce no span.

import {
  ROOT_CONTEXT,
  type Attributes,
  type Span as OtelSpan,
  SpanKind,
  SpanStatusCode,
  type Tracer,
  type TracerProvider,
  trace,
} from "@opentelemetry/api";
import type { Span as AgentSpan, SpanData, Trace, TracingProcessor } from "@openai/agents-core";

import { PricingTable, type Usage, usageAttributes, usageFromOpenAIAgents } from "./cost.ts";
import { DEFAULT_PRICING } from "./pricing.generated.ts";
import { ATTR, COST, OP, SCHEMA_URL, TRANSFER } from "./semconv.ts";

export const VERSION = "0.1.0";

type Entry = { span: OtelSpan | null; kind: string; up: Entry | null; agentName: string | null };

export type ProcessorOptions = {
  tracerProvider?: TracerProvider;
  pricing?: PricingTable;
  costAttributeAliases?: string[];
};

function emitted(entry: Entry | null): Entry | null {
  let current = entry;
  while (current && current.span === null) current = current.up;
  return current;
}

function handoffToolName(agentName: string): string {
  return `transfer_to_${agentName.replace(/\s/g, "_").replace(/[^a-zA-Z0-9]/g, "_")}`;
}

function errorType(error: unknown): string | null {
  if (!error || typeof error !== "object") return null;
  const message = (error as { message?: unknown }).message;
  return typeof message === "string" && message ? message : "agents_sdk_error";
}

export class OtelTracingProcessor implements TracingProcessor {
  private readonly tracer: Tracer;
  private readonly pricing: PricingTable;
  private readonly aliases: string[];
  private readonly entries = new Map<string, Entry>();
  private readonly models = new Map<string, string | null>();

  constructor(options: ProcessorOptions = {}) {
    const provider = options.tracerProvider ?? trace.getTracerProvider();
    this.tracer = provider.getTracer("agent_otel", VERSION, { schemaUrl: SCHEMA_URL });
    this.pricing = options.pricing ?? new PricingTable(DEFAULT_PRICING);
    this.aliases = options.costAttributeAliases ?? [];
  }

  private openSpan(name: string, kind: SpanKind, attributes: Attributes, parent: OtelSpan | null): OtelSpan {
    const context = parent ? trace.setSpan(ROOT_CONTEXT, parent) : ROOT_CONTEXT;
    return this.tracer.startSpan(name, { kind, attributes }, context);
  }

  private static fail(span: OtelSpan, type: string | null): void {
    if (!type) return;
    span.setAttribute(ATTR.errorType, type);
    span.setStatus({ code: SpanStatusCode.ERROR, message: type });
  }

  async onTraceStart(t: Trace): Promise<void> {
    const name = t.name || "Agent workflow";
    const attributes: Attributes = { [ATTR.operationName]: OP.invokeRunner, [ATTR.agentName]: name };
    if (t.groupId) attributes[ATTR.conversationId] = t.groupId;
    const span = this.openSpan(`${OP.invokeRunner} ${name}`, SpanKind.INTERNAL, attributes, null);
    this.entries.set(t.traceId, { span, kind: "runner", up: null, agentName: null });
  }

  async onTraceEnd(t: Trace): Promise<void> {
    const entry = this.entries.get(t.traceId);
    this.entries.delete(t.traceId);
    entry?.span?.end();
  }

  async onSpanStart(span: AgentSpan<SpanData>): Promise<void> {
    const data = span.spanData as SpanData & Record<string, unknown>;
    const up = (span.parentId ? this.entries.get(span.parentId) : undefined) ?? this.entries.get(span.traceId) ?? null;
    const parentEntry = emitted(up);
    const parent = parentEntry?.span ?? null;
    let agentName = up?.agentName ?? null;
    let otel: OtelSpan | null = null;

    switch (data.type) {
      case "agent": {
        const name = String(data.name);
        otel = this.openSpan(`${OP.invokeAgent} ${name}`, SpanKind.INTERNAL,
          { [ATTR.operationName]: OP.invokeAgent, [ATTR.agentName]: name }, parent);
        agentName = name;
        if (parentEntry?.kind === "function" && parentEntry.span) {
          parentEntry.span.setAttributes({ [ATTR.transferMode]: TRANSFER.returnToCaller, [ATTR.transferTargetName]: name });
        }
        break;
      }
      case "generation":
      case "response": {
        const model = typeof data.model === "string" ? data.model : null;
        const attributes: Attributes = { [ATTR.operationName]: OP.chat, [ATTR.providerName]: "openai" };
        if (model) attributes[ATTR.requestModel] = model;
        otel = this.openSpan(model ? `${OP.chat} ${model}` : OP.chat, SpanKind.CLIENT, attributes, parent);
        this.models.set(span.spanId, model);
        break;
      }
      case "function": {
        const name = String(data.name);
        const attributes: Attributes = {
          [ATTR.operationName]: OP.executeTool,
          [ATTR.toolName]: name,
          [ATTR.toolType]: data.mcp_data ? "extension" : "function",
        };
        if (agentName) attributes[ATTR.agentName] = agentName;
        otel = this.openSpan(`${OP.executeTool} ${name}`, SpanKind.INTERNAL, attributes, parent);
        break;
      }
      case "handoff": {
        const attributes: Attributes = { [ATTR.operationName]: OP.executeTool, [ATTR.toolName]: "handoff" };
        if (agentName) attributes[ATTR.agentName] = agentName;
        otel = this.openSpan(`${OP.executeTool} handoff`, SpanKind.INTERNAL, attributes, parent);
        break;
      }
      case "guardrail":
        otel = this.openSpan(`guardrail ${String(data.name)}`, SpanKind.INTERNAL, {}, parent);
        break;
      default:
        break; // task, turn, custom, speech, transcription, mcp_tools: grouping only
    }
    this.entries.set(span.spanId, { span: otel, kind: data.type, up, agentName });
  }

  async onSpanEnd(span: AgentSpan<SpanData>): Promise<void> {
    const entry = this.entries.get(span.spanId);
    this.entries.delete(span.spanId);
    if (!entry?.span) return;
    const data = span.spanData as SpanData & Record<string, unknown>;
    const otel = entry.span;
    const failure = errorType(span.error);

    if (entry.kind === "generation" || entry.kind === "response") {
      this.endModelCall(span.spanId, otel, data);
    } else if (entry.kind === "handoff") {
      const target = typeof data.to_agent === "string" ? data.to_agent : null;
      if (target) {
        const tool = handoffToolName(target);
        otel.updateName(`${OP.executeTool} ${tool}`);
        otel.setAttributes({
          [ATTR.toolName]: tool,
          [ATTR.transferMode]: TRANSFER.passControl,
          [ATTR.transferTargetName]: target,
        });
      }
    } else if (entry.kind === "guardrail") {
      otel.setAttribute("agent_otel.guardrail.triggered", Boolean(data.triggered));
    }
    OtelTracingProcessor.fail(otel, failure);
    otel.end();
  }

  private endModelCall(spanId: string, otel: OtelSpan, data: Record<string, unknown>): void {
    const response = (data._response ?? null) as Record<string, unknown> | null;
    const model = (this.models.get(spanId) ?? null) || (typeof response?.model === "string" ? response.model : null);
    this.models.delete(spanId);
    if (model) {
      otel.updateName(`${OP.chat} ${model}`);
      otel.setAttribute(ATTR.requestModel, model);
    }
    const responseId = typeof data.response_id === "string" ? data.response_id : (response?.id as string | undefined);
    if (responseId) otel.setAttribute(ATTR.responseId, responseId);
    const rawUsage = data.usage ?? response?.usage;
    if (!rawUsage) {
      otel.setAttribute(COST.pricingStatus, "no_usage");
      return;
    }
    const usage: Usage = usageFromOpenAIAgents(rawUsage);
    otel.setAttributes(usageAttributes(usage));
    const cost = this.pricing.cost(model, usage);
    if (!cost) {
      otel.setAttribute(COST.pricingStatus, "unknown_model");
      return;
    }
    otel.setAttributes({
      [COST.pricingStatus]: "priced",
      [COST.pricingKey]: cost.key,
      [COST.totalUsd]: cost.totalUsd,
      [COST.inputUsd]: cost.inputUsd,
      [COST.outputUsd]: cost.outputUsd,
      [COST.cacheReadUsd]: cost.cacheReadUsd,
      [COST.cacheWriteUsd]: cost.cacheWriteUsd,
    });
    for (const alias of this.aliases) otel.setAttribute(alias, cost.totalUsd);
  }

  async shutdown(): Promise<void> {}

  async forceFlush(): Promise<void> {}
}
