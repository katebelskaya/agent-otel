"""Names from the OpenTelemetry GenAI semantic conventions, pinned to one release.

Every `gen_ai.*` name this package writes is defined here, so a convention change is a change to this file.
Source: https://github.com/open-telemetry/semantic-conventions-genai, release v0.1.0 (2026-11-21).
"""

from __future__ import annotations

from enum import StrEnum

SEMCONV_REPO = "open-telemetry/semantic-conventions-genai"
SEMCONV_VERSION = "0.1.0"
SCHEMA_URL = "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev"
CORE_SEMCONV_VERSION = "1.45.0"


class Operation(StrEnum):
    """Well-known values of `gen_ai.operation.name` in the pinned release."""

    CHAT = "chat"
    GENERATE_CONTENT = "generate_content"
    REALTIME_INFERENCE = "realtime_inference"
    USER_SPEECH = "user_speech"
    TEXT_COMPLETION = "text_completion"
    EMBEDDINGS = "embeddings"
    RETRIEVAL = "retrieval"
    FETCH_RESPONSE = "fetch_response"
    CREATE_AGENT = "create_agent"
    INVOKE_AGENT = "invoke_agent"
    EXECUTE_TOOL = "execute_tool"
    INVOKE_WORKFLOW = "invoke_workflow"
    INVOKE_RUNNER = "invoke_runner"
    PLAN = "plan"
    SEARCH_MEMORY = "search_memory"
    CREATE_MEMORY = "create_memory"
    UPDATE_MEMORY = "update_memory"
    UPSERT_MEMORY = "upsert_memory"
    DELETE_MEMORY = "delete_memory"
    CREATE_MEMORY_STORE = "create_memory_store"
    DELETE_MEMORY_STORE = "delete_memory_store"


OPERATIONS: frozenset[str] = frozenset(op.value for op in Operation)
INFERENCE_OPERATIONS: frozenset[str] = frozenset(
    {Operation.CHAT, Operation.GENERATE_CONTENT, Operation.TEXT_COMPLETION, Operation.REALTIME_INFERENCE}
)
INVOCATION_OPERATIONS: frozenset[str] = frozenset(
    {Operation.INVOKE_AGENT, Operation.INVOKE_WORKFLOW, Operation.INVOKE_RUNNER}
)


class Provider(StrEnum):
    """Well-known values of `gen_ai.provider.name` in the pinned release."""

    OPENAI = "openai"
    GCP_GEN_AI = "gcp.gen_ai"
    GCP_VERTEX_AI = "gcp.vertex_ai"
    GCP_GEMINI = "gcp.gemini"
    ANTHROPIC = "anthropic"
    COHERE = "cohere"
    AZURE_AI_INFERENCE = "azure.ai.inference"
    AZURE_AI_OPENAI = "azure.ai.openai"
    IBM_WATSONX_AI = "ibm.watsonx.ai"
    AWS_BEDROCK = "aws.bedrock"
    PERPLEXITY = "perplexity"
    X_AI = "x_ai"
    DEEPSEEK = "deepseek"
    GROQ = "groq"
    MISTRAL = "mistral"
    MOONSHOT_AI = "moonshot_ai"
    OLLAMA = "ollama"


PROVIDERS: frozenset[str] = frozenset(p.value for p in Provider)


class TransferMode(StrEnum):
    """Values of `gen_ai.transfer.mode`."""

    RETURN_TO_CALLER = "return_to_caller"
    PASS_CONTROL = "pass_control"


# Common
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"
GEN_AI_OUTPUT_TYPE = "gen_ai.output.type"
ERROR_TYPE = "error.type"
SERVER_ADDRESS = "server.address"
SERVER_PORT = "server.port"

# Request
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
GEN_AI_REQUEST_TOP_P = "gen_ai.request.top_p"
GEN_AI_REQUEST_TOP_K = "gen_ai.request.top_k"
GEN_AI_REQUEST_STOP_SEQUENCES = "gen_ai.request.stop_sequences"
GEN_AI_REQUEST_FREQUENCY_PENALTY = "gen_ai.request.frequency_penalty"
GEN_AI_REQUEST_PRESENCE_PENALTY = "gen_ai.request.presence_penalty"
GEN_AI_REQUEST_SEED = "gen_ai.request.seed"
GEN_AI_REQUEST_CHOICE_COUNT = "gen_ai.request.choice.count"
GEN_AI_REQUEST_STREAM = "gen_ai.request.stream"
GEN_AI_REQUEST_REASONING_LEVEL = "gen_ai.request.reasoning.level"

REQUEST_PARAMS: dict[str, str] = {
    "max_tokens": GEN_AI_REQUEST_MAX_TOKENS,
    "temperature": GEN_AI_REQUEST_TEMPERATURE,
    "top_p": GEN_AI_REQUEST_TOP_P,
    "top_k": GEN_AI_REQUEST_TOP_K,
    "stop_sequences": GEN_AI_REQUEST_STOP_SEQUENCES,
    "frequency_penalty": GEN_AI_REQUEST_FREQUENCY_PENALTY,
    "presence_penalty": GEN_AI_REQUEST_PRESENCE_PENALTY,
    "seed": GEN_AI_REQUEST_SEED,
    "choice_count": GEN_AI_REQUEST_CHOICE_COUNT,
    "stream": GEN_AI_REQUEST_STREAM,
    "reasoning_level": GEN_AI_REQUEST_REASONING_LEVEL,
}

# Response
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_ID = "gen_ai.response.id"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"

# Usage
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS = "gen_ai.usage.cache_read.input_tokens"
GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS = "gen_ai.usage.cache_write.input_tokens"
GEN_AI_USAGE_REASONING_OUTPUT_TOKENS = "gen_ai.usage.reasoning.output_tokens"

# Agents
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_AGENT_ID = "gen_ai.agent.id"
GEN_AI_AGENT_DESCRIPTION = "gen_ai.agent.description"
GEN_AI_AGENT_VERSION = "gen_ai.agent.version"

# Tools and transfers
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"
GEN_AI_TOOL_TYPE = "gen_ai.tool.type"
GEN_AI_TOOL_DESCRIPTION = "gen_ai.tool.description"
GEN_AI_TOOL_DEFINITIONS = "gen_ai.tool.definitions"
GEN_AI_TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"
GEN_AI_TOOL_CALL_RESULT = "gen_ai.tool.call.result"
GEN_AI_TRANSFER_MODE = "gen_ai.transfer.mode"
GEN_AI_TRANSFER_TARGET_NAME = "gen_ai.transfer.target.name"

# Content (opt-in)
GEN_AI_SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"
GEN_AI_INPUT_MESSAGES = "gen_ai.input.messages"
GEN_AI_OUTPUT_MESSAGES = "gen_ai.output.messages"

CONTENT_ATTRIBUTES: frozenset[str] = frozenset(
    {
        GEN_AI_SYSTEM_INSTRUCTIONS,
        GEN_AI_INPUT_MESSAGES,
        GEN_AI_OUTPUT_MESSAGES,
        GEN_AI_TOOL_CALL_ARGUMENTS,
        GEN_AI_TOOL_CALL_RESULT,
    }
)

CAPTURE_CONTENT_ENV = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT"

# Metrics in the pinned release that this package records.
METRIC_INFERENCE_DURATION = "gen_ai.client.inference.duration"
METRIC_INVOKE_AGENT_DURATION = "gen_ai.invoke_agent.duration"
METRIC_CLIENT_INVOKE_AGENT_DURATION = "gen_ai.client.invoke_agent.duration"
METRIC_EXECUTE_TOOL_DURATION = "gen_ai.execute_tool.duration"
METRIC_USAGE_INPUT_TOKENS = "gen_ai.client.inference.usage.input_tokens"
METRIC_USAGE_OUTPUT_TOKENS = "gen_ai.client.inference.usage.output_tokens"
METRIC_USAGE_CACHE_READ_INPUT_TOKENS = "gen_ai.client.inference.usage.cache_read.input_tokens"
METRIC_USAGE_CACHE_WRITE_INPUT_TOKENS = "gen_ai.client.inference.usage.cache_write.input_tokens"
METRIC_USAGE_REASONING_OUTPUT_TOKENS = "gen_ai.client.inference.usage.reasoning.output_tokens"

DURATION_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
AGENT_DURATION_BUCKETS = (
    0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800, 3600, 7200, 21600, 43200, 86400,
)  # fmt: skip

# This package's own namespace: cost and roll-up counts are not part of the conventions.
COST_TOTAL_USD = "agent_otel.cost.total_usd"
COST_INPUT_USD = "agent_otel.cost.input_usd"
COST_OUTPUT_USD = "agent_otel.cost.output_usd"
COST_CACHE_READ_USD = "agent_otel.cost.cache_read_usd"
COST_CACHE_WRITE_USD = "agent_otel.cost.cache_write_usd"
COST_REPORTED_USD = "agent_otel.cost.reported_usd"
PRICING_KEY = "agent_otel.pricing.key"
PRICING_STATUS = "agent_otel.pricing.status"
INFERENCE_COUNT = "agent_otel.inference.count"
TOOL_COUNT = "agent_otel.tool.count"
SDK_NAME = "agent_otel.sdk.name"
METRIC_COST = "agent_otel.cost"
