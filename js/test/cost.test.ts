import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { DEFAULT_PRICING, normalizeModelName, PricingTable, usageFromOpenAIAgents } from "../src/index.ts";

type Case = {
  model: string;
  date: string;
  usage: {
    inputTokens: number;
    outputTokens: number;
    cacheReadInputTokens: number;
    cacheWriteInputTokens: number;
    reasoningOutputTokens: number;
  };
  expected: { key: string; tier: string; totalUsd: number } | null;
};

const fixture = JSON.parse(readFileSync(new URL("./fixtures/cost-cases.json", import.meta.url), "utf8")) as {
  cases: Case[];
};
const table = new PricingTable(DEFAULT_PRICING);

test("costs match the Python package for every fixture case", () => {
  assert.ok(fixture.cases.length >= 10);
  for (const item of fixture.cases) {
    const cost = table.cost(item.model, item.usage, new Date(`${item.date}T12:00:00Z`));
    if (item.expected === null) {
      assert.equal(cost, null, item.model);
      continue;
    }
    assert.ok(cost, item.model);
    assert.equal(cost.key, item.expected.key, item.model);
    assert.equal(cost.tier, item.expected.tier, item.model);
    assert.ok(Math.abs(cost.totalUsd - item.expected.totalUsd) < 1e-12, `${item.model}: ${cost.totalUsd}`);
  }
});

test("model names resolve without guessing", () => {
  assert.equal(table.lookup("gpt-4o-mini-2024-07-18")?.key, "gpt-4o-mini");
  assert.equal(table.lookup("anthropic.claude-haiku-4-5-20251001-v1:0")?.key, "claude-haiku-4-5");
  assert.equal(table.lookup("gpt-4o-audio-preview"), null);
  assert.equal(normalizeModelName(" Models/Gemini-3.8-Flash "), "gemini-3.8-flash");
});

test("agents SDK usage details are read wherever the provider puts them", () => {
  const usage = usageFromOpenAIAgents({
    input_tokens: 1450,
    output_tokens: 60,
    details: { input_tokens_details: { cached_tokens: 1024 }, output_tokens_details: { reasoning_tokens: 12 } },
  });
  assert.deepEqual(usage, {
    inputTokens: 1450,
    outputTokens: 60,
    cacheReadInputTokens: 1024,
    cacheWriteInputTokens: 0,
    reasoningOutputTokens: 12,
  });
});
