import assert from "node:assert/strict";
import { test } from "node:test";

import { Agent, getGlobalTraceProvider, Runner, setTraceProcessors, setTracingDisabled, tool } from "@openai/agents-core";
import { assistantMessage, functionCall } from "@openai/agents-core/testing";
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  type ReadableSpan,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace-base";

import { ATTR, COST, OtelTracingProcessor, SCHEMA_URL, UsageRollupSpanProcessor } from "../src/index.ts";
import { ScriptedChatModel } from "../src/testing.ts";

const getWeather = tool({
  name: "get_weather",
  description: "Forecast for a city on a day.",
  parameters: {
    type: "object",
    properties: { city: { type: "string" }, day: { type: "string" } },
    required: ["city", "day"],
    additionalProperties: false,
  },
  strict: true,
  execute: async (input) => {
    const { city, day } = input as { city: string; day: string };
    return `${day} in ${city}: sunny, 24 C`;
  },
});

function setup(): InMemorySpanExporter {
  const exporter = new InMemorySpanExporter();
  const provider = new BasicTracerProvider({
    spanProcessors: [new UsageRollupSpanProcessor(), new SimpleSpanProcessor(exporter)],
  });
  setTraceProcessors([new OtelTracingProcessor({ tracerProvider: provider })]);
  setTracingDisabled(false);
  return exporter;
}

function byName(spans: ReadableSpan[], name: string): ReadableSpan[] {
  return spans.filter((span) => span.name === name);
}

function one(spans: ReadableSpan[], name: string): ReadableSpan {
  const found = byName(spans, name);
  assert.equal(found.length, 1, `expected one ${name}, got ${spans.map((s) => s.name).join(", ")}`);
  return found[0];
}

function childNames(spans: ReadableSpan[], parent: ReadableSpan): string[] {
  const id = parent.spanContext().spanId;
  return spans
    .filter((span) => span.parentSpanContext?.spanId === id)
    .sort((a, b) => a.startTime[0] - b.startTime[0] || a.startTime[1] - b.startTime[1])
    .map((span) => span.name);
}

test("handoff then a tool: the same span tree and attributes as the Python package", async () => {
  const exporter = setup();
  const planner = new Agent({
    name: "Planner",
    instructions: "Plan the day.",
    tools: [getWeather],
    model: new ScriptedChatModel("gpt-6.2-sol", [
      {
        output: [functionCall("get_weather", { city: "Lisbon", day: "Saturday" }, { callId: "call_w1" })],
        inputTokens: 1450,
        outputTokens: 60,
        cachedTokens: 1024,
      },
      { output: [assistantMessage("Saturday looks sunny.")], inputTokens: 1620, outputTokens: 180 },
    ]),
  });
  const triage = new Agent({
    name: "Triage",
    instructions: "Route the request.",
    handoffs: [planner],
    model: new ScriptedChatModel("gpt-6-luna", [
      { output: [functionCall("transfer_to_Planner", {}, { callId: "call_h1" })], inputTokens: 820, outputTokens: 12 },
    ]),
  });

  const result = await new Runner({ workflowName: "Trip helper", groupId: "conv-42" }).run(triage, "Plan Saturday");
  assert.match(String(result.finalOutput), /sunny/);
  await getGlobalTraceProvider().forceFlush();
  const spans = exporter.getFinishedSpans() as ReadableSpan[];

  const root = one(spans, "invoke_runner Trip helper");
  assert.equal(root.parentSpanContext, undefined);
  assert.equal(root.instrumentationScope.schemaUrl, SCHEMA_URL);
  assert.equal(root.attributes[ATTR.conversationId], "conv-42");
  assert.deepEqual(childNames(spans, root), ["invoke_agent Triage", "invoke_agent Planner"]);

  const triageSpan = one(spans, "invoke_agent Triage");
  assert.deepEqual(childNames(spans, triageSpan), ["chat gpt-6-luna", "execute_tool transfer_to_Planner"]);
  const handoff = one(spans, "execute_tool transfer_to_Planner").attributes;
  assert.equal(handoff[ATTR.transferMode], "pass_control");
  assert.equal(handoff[ATTR.transferTargetName], "Planner");

  const plannerSpan = one(spans, "invoke_agent Planner");
  assert.deepEqual(childNames(spans, plannerSpan), ["chat gpt-6.2-sol", "execute_tool get_weather", "chat gpt-6.2-sol"]);
  assert.equal(one(spans, "execute_tool get_weather").attributes[ATTR.agentName], "Planner");

  const luna = one(spans, "chat gpt-6-luna").attributes;
  assert.equal(luna[ATTR.providerName], "openai");
  assert.equal(luna[ATTR.usageInputTokens], 820);
  assert.ok(Math.abs(Number(luna[COST.totalUsd]) - 0.000088) < 1e-12);
  const cached = byName(spans, "chat gpt-6.2-sol")[0].attributes;
  assert.equal(cached[ATTR.usageCacheReadInputTokens], 1024);

  assert.equal(root.attributes[ATTR.usageInputTokens], 820 + 1450 + 1620);
  assert.equal(root.attributes[COST.inferenceCount], 3);
  assert.equal(root.attributes[COST.toolCount], 2);
  const total = 0.000088 + 0.0015544 + (1620 * 2.0 + 180 * 10.0) / 1e6;
  assert.ok(Math.abs(Number(root.attributes[COST.totalUsd]) - total) < 1e-9);
});
