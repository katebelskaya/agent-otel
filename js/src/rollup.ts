// Subtree totals on invocation spans, like the Python UsageRollupSpanProcessor: each finished span adds its
// usage, cost and call counts to its parent, and an open invoke_* parent gets the running totals.

import type { Context } from "@opentelemetry/api";
import type { ReadableSpan, Span, SpanProcessor } from "@opentelemetry/sdk-trace-base";

import { ATTR, COST, INFERENCE_OPERATIONS, INVOCATION_OPERATIONS, OP } from "./semconv.ts";

type Totals = {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  reasoning: number;
  usageCalls: number;
  costUsd: number;
  pricedCalls: number;
  inferenceCalls: number;
  toolCalls: number;
};

function empty(): Totals {
  return {
    input: 0, output: 0, cacheRead: 0, cacheWrite: 0, reasoning: 0,
    usageCalls: 0, costUsd: 0, pricedCalls: 0, inferenceCalls: 0, toolCalls: 0,
  };
}

function merge(into: Totals, from: Totals): void {
  for (const key of Object.keys(from) as (keyof Totals)[]) into[key] += from[key];
}

function num(value: unknown): number {
  return typeof value === "number" ? value : 0;
}

function parentId(span: ReadableSpan): string | undefined {
  const withContext = span as ReadableSpan & { parentSpanContext?: { spanId: string }; parentSpanId?: string };
  return withContext.parentSpanContext?.spanId ?? withContext.parentSpanId;
}

export class UsageRollupSpanProcessor implements SpanProcessor {
  private readonly open = new Map<string, Span>();
  private readonly totals = new Map<string, Totals>();

  onStart(span: Span, _parentContext: Context): void {
    this.open.set(span.spanContext().spanId, span);
    const operation = span.attributes[ATTR.operationName];
    if (typeof operation === "string" && INVOCATION_OPERATIONS.has(operation)) {
      span.setAttributes({ [COST.inferenceCount]: 0, [COST.toolCount]: 0 });
    }
  }

  onEnd(span: ReadableSpan): void {
    const id = span.spanContext().spanId;
    this.open.delete(id);
    const totals = this.totals.get(id) ?? empty();
    this.totals.delete(id);
    const attrs = span.attributes;
    const operation = attrs[ATTR.operationName];
    if (typeof operation === "string" && INFERENCE_OPERATIONS.has(operation)) {
      totals.inferenceCalls += 1;
      if (ATTR.usageInputTokens in attrs || ATTR.usageOutputTokens in attrs) {
        totals.input += num(attrs[ATTR.usageInputTokens]);
        totals.output += num(attrs[ATTR.usageOutputTokens]);
        totals.cacheRead += num(attrs[ATTR.usageCacheReadInputTokens]);
        totals.cacheWrite += num(attrs[ATTR.usageCacheWriteInputTokens]);
        totals.reasoning += num(attrs[ATTR.usageReasoningOutputTokens]);
        totals.usageCalls += 1;
      }
      if (typeof attrs[COST.totalUsd] === "number") {
        totals.costUsd += num(attrs[COST.totalUsd]);
        totals.pricedCalls += 1;
      }
    } else if (operation === OP.executeTool) {
      totals.toolCalls += 1;
    }
    const parent = parentId(span);
    if (!parent) return;
    const parentTotals = this.totals.get(parent) ?? empty();
    merge(parentTotals, totals);
    this.totals.set(parent, parentTotals);
    const parentSpan = this.open.get(parent);
    const parentOperation = parentSpan?.attributes[ATTR.operationName];
    if (!parentSpan || typeof parentOperation !== "string" || !INVOCATION_OPERATIONS.has(parentOperation)) return;
    parentSpan.setAttributes({ [COST.inferenceCount]: parentTotals.inferenceCalls, [COST.toolCount]: parentTotals.toolCalls });
    if (parentTotals.usageCalls) {
      parentSpan.setAttributes({
        [ATTR.usageInputTokens]: parentTotals.input,
        [ATTR.usageOutputTokens]: parentTotals.output,
      });
      if (parentTotals.cacheRead) parentSpan.setAttribute(ATTR.usageCacheReadInputTokens, parentTotals.cacheRead);
      if (parentTotals.cacheWrite) parentSpan.setAttribute(ATTR.usageCacheWriteInputTokens, parentTotals.cacheWrite);
      if (parentTotals.reasoning) parentSpan.setAttribute(ATTR.usageReasoningOutputTokens, parentTotals.reasoning);
    }
    if (parentTotals.pricedCalls) {
      parentSpan.setAttribute(COST.totalUsd, Math.round(parentTotals.costUsd * 1e10) / 1e10);
    }
  }

  async forceFlush(): Promise<void> {}

  async shutdown(): Promise<void> {
    this.open.clear();
    this.totals.clear();
  }
}
