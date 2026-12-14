// The "weekend trip" workflow on the OpenAI Agents SDK (JS), with scripted models. Writes the finished spans
// as JSON for the Python demo, which renders the tree and runs the conformance checker on them.
//
//   node demo.ts ../out/traces/openai-agents-js.spans.json

import { readFileSync, writeFileSync } from "node:fs";

import { Agent, getGlobalTraceProvider, Runner, setTraceProcessors, setTracingDisabled, tool } from "@openai/agents-core";
import { assistantMessage, functionCall } from "@openai/agents-core/testing";
import { BasicTracerProvider, InMemorySpanExporter, SimpleSpanProcessor } from "@opentelemetry/sdk-trace-base";

import { OtelTracingProcessor, UsageRollupSpanProcessor } from "./src/index.ts";
import { ScriptedChatModel } from "./src/testing.ts";

const parameters = (names: string[]) => ({
  type: "object" as const,
  properties: Object.fromEntries(names.map((name) => [name, { type: "string" as const }])),
  required: names,
  additionalProperties: false as const,
});

const getWeather = tool({
  name: "get_weather",
  description: "Forecast for a city on a day.",
  parameters: parameters(["city", "day"]),
  strict: true,
  execute: async () => "Saturday in Lisbon: sunny, 24 C, light wind",
});
const listEvents = tool({
  name: "list_events",
  description: "Open-air events in a city this weekend.",
  parameters: parameters(["city"]),
  strict: true,
  execute: async () => "Street market on Saturday morning; river concert at 21:00",
});

const exporter = new InMemorySpanExporter();
const provider = new BasicTracerProvider({
  spanProcessors: [new UsageRollupSpanProcessor(), new SimpleSpanProcessor(exporter)],
});
setTraceProcessors([new OtelTracingProcessor({ tracerProvider: provider })]);
setTracingDisabled(false);

const planner = new Agent({
  name: "Planner",
  instructions: "Plan the day.",
  tools: [getWeather, listEvents],
  model: new ScriptedChatModel("gpt-6.2-sol", [
    {
      output: [
        functionCall("get_weather", { city: "Lisbon", day: "Saturday" }, { callId: "call_w1" }),
        functionCall("list_events", { city: "Lisbon" }, { callId: "call_e1" }),
      ],
      inputTokens: 1450,
      outputTokens: 74,
      cachedTokens: 1024,
    },
    {
      output: [assistantMessage("Sunny Saturday: market in the morning, river concert at 21:00.")],
      inputTokens: 1690,
      outputTokens: 180,
      cachedTokens: 1408,
    },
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

await new Runner({ workflowName: "Weekend trip", groupId: "trip-001" }).run(triage, "Plan a sunny Saturday in Lisbon");
await getGlobalTraceProvider().forceFlush();

const nanos = ([seconds, nanoseconds]: [number, number]) => (BigInt(seconds) * 1_000_000_000n + BigInt(nanoseconds)).toString();
const spans = exporter.getFinishedSpans().map((span) => ({
  name: span.name,
  kind: span.kind,
  traceId: span.spanContext().traceId,
  spanId: span.spanContext().spanId,
  parentSpanId: span.parentSpanContext?.spanId ?? null,
  startTime: nanos(span.startTime),
  endTime: nanos(span.endTime),
  status: { code: span.status.code },
  attributes: span.attributes,
}));
const sdkVersion = JSON.parse(
  readFileSync(new URL("./node_modules/@openai/agents-core/package.json", import.meta.url), "utf8"),
).version as string;
writeFileSync(process.argv[2] ?? "spans.json", JSON.stringify({ sdkVersion, spans }, null, 2));
await provider.shutdown();
