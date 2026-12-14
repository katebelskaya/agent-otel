// Names from the OpenTelemetry GenAI semantic conventions, pinned to the same release as the Python package:
// open-telemetry/semantic-conventions-genai v0.1.0.

export const SCHEMA_URL = "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev";

export const OP = {
  chat: "chat",
  executeTool: "execute_tool",
  invokeAgent: "invoke_agent",
  invokeRunner: "invoke_runner",
} as const;

export const INVOCATION_OPERATIONS = new Set<string>(["invoke_agent", "invoke_workflow", "invoke_runner"]);
export const INFERENCE_OPERATIONS = new Set<string>(["chat", "generate_content", "text_completion"]);

export const ATTR = {
  operationName: "gen_ai.operation.name",
  providerName: "gen_ai.provider.name",
  conversationId: "gen_ai.conversation.id",
  requestModel: "gen_ai.request.model",
  requestTemperature: "gen_ai.request.temperature",
  requestTopP: "gen_ai.request.top_p",
  requestMaxTokens: "gen_ai.request.max_tokens",
  responseModel: "gen_ai.response.model",
  responseId: "gen_ai.response.id",
  usageInputTokens: "gen_ai.usage.input_tokens",
  usageOutputTokens: "gen_ai.usage.output_tokens",
  usageCacheReadInputTokens: "gen_ai.usage.cache_read.input_tokens",
  usageCacheWriteInputTokens: "gen_ai.usage.cache_write.input_tokens",
  usageReasoningOutputTokens: "gen_ai.usage.reasoning.output_tokens",
  agentName: "gen_ai.agent.name",
  toolName: "gen_ai.tool.name",
  toolType: "gen_ai.tool.type",
  toolCallId: "gen_ai.tool.call.id",
  transferMode: "gen_ai.transfer.mode",
  transferTargetName: "gen_ai.transfer.target.name",
  errorType: "error.type",
  serverAddress: "server.address",
} as const;

// The package's own namespace: cost and roll-up counts are not part of the conventions.
export const COST = {
  totalUsd: "agent_otel.cost.total_usd",
  inputUsd: "agent_otel.cost.input_usd",
  outputUsd: "agent_otel.cost.output_usd",
  cacheReadUsd: "agent_otel.cost.cache_read_usd",
  cacheWriteUsd: "agent_otel.cost.cache_write_usd",
  pricingKey: "agent_otel.pricing.key",
  pricingStatus: "agent_otel.pricing.status",
  inferenceCount: "agent_otel.inference.count",
  toolCount: "agent_otel.tool.count",
} as const;

export const TRANSFER = { passControl: "pass_control", returnToCaller: "return_to_caller" } as const;
