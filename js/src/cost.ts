// Usage normalization and cost math: the same rules as the Python package (SPEC.md, sections 4.1 to 4.3).

export type LongContextTier = {
  aboveInputTokens: number;
  input: number | null;
  output: number | null;
  cacheRead: number | null;
  cacheWrite: number | null;
};

export type PriceSet = {
  from: string | null;
  input: number;
  output: number;
  cacheRead: number | null;
  cacheWrite: number | null;
  longContext: LongContextTier | null;
};

export type ModelEntry = { provider: string | null; aliases: string[]; schedule: PriceSet[] };

export type PricingData = {
  sources: Record<string, { url: string; readOn: string }>;
  models: Record<string, ModelEntry>;
};

/** Token counts in the conventions' shape: input includes cache reads and writes; output includes reasoning. */
export type Usage = {
  inputTokens: number;
  outputTokens: number;
  cacheReadInputTokens: number;
  cacheWriteInputTokens: number;
  reasoningOutputTokens: number;
};

export type Cost = {
  key: string;
  tier: "base" | "long_context";
  inputUsd: number;
  outputUsd: number;
  cacheReadUsd: number;
  cacheWriteUsd: number;
  totalUsd: number;
};

const PATH_PREFIXES = [
  "publishers/google/models/",
  "models/",
  "openai/",
  "anthropic/",
  "google/",
  "gemini/",
  "vertex_ai/",
  "bedrock/",
  "azure/",
  "azure_ai/",
];
const BEDROCK_PREFIX =
  /^(?:(?:global|us|us-gov|eu|apac|jp|au|ca)\.)?(?:anthropic|amazon|meta|mistral|cohere|ai21|deepseek|openai)\./;
const BEDROCK_VERSION = /-v\d+(?::\d+)?$/;
const VERTEX_VERSION = /@(?:\d{8}|\d{3}|latest)$/;
const VERSION_SUFFIX = /^(?:-(?:\d{8}|\d{4}-\d{2}-\d{2}|\d{3}|latest))+$/;
const PER_TOKENS = 1_000_000;

export function emptyUsage(): Usage {
  return { inputTokens: 0, outputTokens: 0, cacheReadInputTokens: 0, cacheWriteInputTokens: 0, reasoningOutputTokens: 0 };
}

export function normalizeModelName(name: string): string {
  let normalized = name.trim().toLowerCase();
  let stripped = true;
  while (stripped) {
    stripped = false;
    for (const prefix of PATH_PREFIXES) {
      if (normalized.startsWith(prefix)) {
        normalized = normalized.slice(prefix.length);
        stripped = true;
      }
    }
  }
  return normalized.replace(BEDROCK_PREFIX, "").replace(BEDROCK_VERSION, "").replace(VERTEX_VERSION, "");
}

function round10(value: number): number {
  return Math.round(value * 1e10) / 1e10;
}

export class PricingTable {
  readonly data: PricingData;
  private readonly index = new Map<string, { key: string; entry: ModelEntry }>();

  constructor(data: PricingData) {
    this.data = data;
    for (const [key, entry] of Object.entries(data.models)) {
      this.index.set(normalizeModelName(key), { key, entry });
    }
    for (const [key, entry] of Object.entries(data.models)) {
      for (const alias of entry.aliases) {
        const name = normalizeModelName(alias);
        if (!this.index.has(name)) this.index.set(name, { key, entry });
      }
    }
  }

  /** Exact key or alias, else the longest key followed by a date or version suffix; never a guess. */
  lookup(name: string | null | undefined): { key: string; entry: ModelEntry } | null {
    if (!name) return null;
    const normalized = normalizeModelName(name);
    if (!normalized) return null;
    const exact = this.index.get(normalized);
    if (exact) return exact;
    let best: { key: string; entry: ModelEntry } | null = null;
    let bestLength = -1;
    for (const [key, value] of this.index) {
      if (normalized.startsWith(key) && VERSION_SUFFIX.test(normalized.slice(key.length)) && key.length > bestLength) {
        best = value;
        bestLength = key.length;
      }
    }
    return best;
  }

  /** The cost of one model call, or null when the model is not in the table. */
  cost(model: string | null | undefined, usage: Usage, at: Date = new Date()): Cost | null {
    const found = this.lookup(model);
    if (!found) return null;
    const day = at.toISOString().slice(0, 10);
    let prices = found.entry.schedule[0];
    for (const candidate of found.entry.schedule) {
      if (candidate.from === null || candidate.from <= day) prices = candidate;
    }
    let tier: Cost["tier"] = "base";
    let input = prices.input;
    let output = prices.output;
    let cacheRead = prices.cacheRead;
    let cacheWrite = prices.cacheWrite;
    const longContext = prices.longContext;
    if (longContext && usage.inputTokens > longContext.aboveInputTokens) {
      tier = "long_context";
      input = longContext.input ?? input;
      output = longContext.output ?? output;
      cacheRead = longContext.cacheRead ?? cacheRead;
      cacheWrite = longContext.cacheWrite ?? cacheWrite;
    }
    const uncached = Math.max(usage.inputTokens - usage.cacheReadInputTokens - usage.cacheWriteInputTokens, 0);
    const inputUsd = (uncached * input) / PER_TOKENS;
    const outputUsd = (usage.outputTokens * output) / PER_TOKENS;
    const cacheReadUsd = (usage.cacheReadInputTokens * (cacheRead ?? input)) / PER_TOKENS;
    const cacheWriteUsd = (usage.cacheWriteInputTokens * (cacheWrite ?? input)) / PER_TOKENS;
    return {
      key: found.key,
      tier,
      inputUsd: round10(inputUsd),
      outputUsd: round10(outputUsd),
      cacheReadUsd: round10(cacheReadUsd),
      cacheWriteUsd: round10(cacheWriteUsd),
      totalUsd: round10(inputUsd + outputUsd + cacheReadUsd + cacheWriteUsd),
    };
  }
}

function count(source: unknown, key: string): number {
  if (source === null || typeof source !== "object") return 0;
  const value = (source as Record<string, unknown>)[key];
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

function nested(source: unknown, key: string): unknown {
  if (source === null || typeof source !== "object") return undefined;
  return (source as Record<string, unknown>)[key];
}

/** OpenAI Agents SDK (JS) generation usage: top-level input/output, provider details under `details`. */
export function usageFromOpenAIAgents(usage: unknown): Usage {
  const details = nested(usage, "details");
  const pick = (...keys: [unknown, string][]): number => {
    for (const [source, key] of keys) {
      const value = count(source, key);
      if (value) return value;
    }
    return 0;
  };
  return {
    inputTokens: count(usage, "input_tokens"),
    outputTokens: count(usage, "output_tokens"),
    cacheReadInputTokens: pick(
      [details, "cached_tokens"],
      [nested(details, "input_tokens_details"), "cached_tokens"],
      [nested(details, "prompt_tokens_details"), "cached_tokens"],
      [nested(usage, "input_tokens_details"), "cached_tokens"],
    ),
    cacheWriteInputTokens: pick(
      [details, "cache_write_tokens"],
      [nested(details, "input_tokens_details"), "cache_write_tokens"],
      [nested(usage, "input_tokens_details"), "cache_write_tokens"],
    ),
    reasoningOutputTokens: pick(
      [details, "reasoning_tokens"],
      [nested(details, "output_tokens_details"), "reasoning_tokens"],
      [nested(details, "completion_tokens_details"), "reasoning_tokens"],
      [nested(usage, "output_tokens_details"), "reasoning_tokens"],
    ),
  };
}

export function usageAttributes(usage: Usage): Record<string, number> {
  const attrs: Record<string, number> = {
    "gen_ai.usage.input_tokens": usage.inputTokens,
    "gen_ai.usage.output_tokens": usage.outputTokens,
  };
  if (usage.cacheReadInputTokens) attrs["gen_ai.usage.cache_read.input_tokens"] = usage.cacheReadInputTokens;
  if (usage.cacheWriteInputTokens) attrs["gen_ai.usage.cache_write.input_tokens"] = usage.cacheWriteInputTokens;
  if (usage.reasoningOutputTokens) attrs["gen_ai.usage.reasoning.output_tokens"] = usage.reasoningOutputTokens;
  return attrs;
}
