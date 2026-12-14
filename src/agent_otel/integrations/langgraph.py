"""LangGraph (and plain LangChain): a callback handler that writes GenAI spans.

    handler = AgentOtelCallbackHandler(telemetry, agent_nodes={"triage", "planner"})
    graph.invoke(inputs, config={"callbacks": [handler]})

Mapping (SPEC.md, section 3.1): the top-level graph run -> `invoke_workflow {graph name}`; a node named in
`agent_nodes` -> `invoke_agent {node}` (in `workflow_nodes` -> `invoke_workflow`); chat model runs ->
`chat {model}`; tool runs -> `execute_tool {tool}`. A tool whose name starts with `transfer_to_` or
`handoff_to_`, or that returns a `Command` with `goto`, gets the `pass_control` transfer refinement.
Other runs (internal runnables, plain nodes) produce no span; their children attach to the nearest span.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from opentelemetry.trace import Span

from .. import content
from .. import semconv as sc
from ..telemetry import CURRENT, GenAITelemetry
from ..usage import Usage
from . import never_raise

# LangChain integrations report LangSmith's provider names (`ls_provider`); the conventions use their own.
PROVIDERS: dict[str, str] = {
    "openai": sc.Provider.OPENAI,
    "anthropic": sc.Provider.ANTHROPIC,
    "google_genai": sc.Provider.GCP_GEMINI,
    "google_vertexai": sc.Provider.GCP_VERTEX_AI,
    "google": sc.Provider.GCP_GEN_AI,
    "bedrock": sc.Provider.AWS_BEDROCK,
    "amazon_bedrock": sc.Provider.AWS_BEDROCK,
    "bedrock_converse": sc.Provider.AWS_BEDROCK,
    "azure": sc.Provider.AZURE_AI_OPENAI,
    "azure_openai": sc.Provider.AZURE_AI_OPENAI,
    "azure_ai": sc.Provider.AZURE_AI_INFERENCE,
    "mistralai": sc.Provider.MISTRAL,
    "mistral": sc.Provider.MISTRAL,
    "groq": sc.Provider.GROQ,
    "ollama": sc.Provider.OLLAMA,
    "deepseek": sc.Provider.DEEPSEEK,
    "xai": sc.Provider.X_AI,
    "cohere": sc.Provider.COHERE,
    "perplexity": sc.Provider.PERPLEXITY,
}

# LangGraph raises these to move control (handoffs, interrupts); they are not failures.
_CONTROL_FLOW = {"GraphBubbleUp", "ParentCommand", "GraphInterrupt", "NodeInterrupt"}


@dataclass
class _Run:
    span: Span | None
    kind: str
    anchor: Span | None  # the span children attach to: this run's span, else the nearest ancestor's
    agent_name: str | None
    conversation_id: str | None


def _is_control_flow(error: BaseException) -> bool:
    return any(cls.__name__ in _CONTROL_FLOW for cls in type(error).__mro__)


def _role(message: Any) -> str:
    kind = getattr(message, "type", "")
    return {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}.get(
        kind, str(kind) or "user"
    )


def _text(message: Any) -> str:
    value = getattr(message, "content", "")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in value)
    return str(value)


def _messages(batch: Sequence[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """LangChain messages -> (system instructions, input messages) in the conventions' structure."""
    system: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []
    for message in batch:
        role = _role(message)
        if role == "system":
            system.append(content.text_part(_text(message)))
        elif role == "tool":
            messages.append(content.tool_result(getattr(message, "tool_call_id", None), _text(message)))
        elif role == "assistant":
            calls = [
                content.tool_call(c.get("id"), c.get("name", ""), c.get("args")) for c in message.tool_calls
            ]
            messages.append(content.assistant(_text(message) or None, tool_calls=calls))
        else:
            messages.append(content.message(role, [content.text_part(_text(message))]))
    return system, messages


class AgentOtelCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler for LangGraph graphs, agents and plain chains."""

    raise_error = False
    run_inline = True

    def __init__(
        self,
        telemetry: GenAITelemetry | None = None,
        *,
        agent_nodes: Iterable[str] = (),
        workflow_nodes: Iterable[str] = (),
        transfer_prefixes: Sequence[str] = ("transfer_to_", "handoff_to_"),
    ):
        super().__init__()
        self.telemetry = telemetry or GenAITelemetry()
        self.agent_nodes = set(agent_nodes)
        self.workflow_nodes = set(workflow_nodes)
        self.transfer_prefixes = tuple(transfer_prefixes)
        self._runs: dict[UUID, _Run] = {}
        self._lock = Lock()

    def _get(self, run_id: UUID | None) -> _Run | None:
        if run_id is None:
            return None
        with self._lock:
            return self._runs.get(run_id)

    def _put(self, run_id: UUID, run: _Run) -> None:
        with self._lock:
            self._runs[run_id] = run

    def _pop(self, run_id: UUID) -> _Run | None:
        with self._lock:
            return self._runs.pop(run_id, None)

    # ----------------------------------------------------------------- chains

    @never_raise
    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        meta = metadata or {}
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        parent = self._get(parent_run_id)
        conversation_id = meta.get("thread_id") or (parent.conversation_id if parent else None)
        anchor = parent.anchor if parent else CURRENT
        agent_name = parent.agent_name if parent else None
        tel = self.telemetry
        span: Span | None = None
        kind = "pass"

        is_node = meta.get("langgraph_node") == name
        already_inside = parent is not None and parent.agent_name == name and parent.kind == "agent"
        if parent_run_id is None or parent is None:
            span = tel.start_invocation(
                sc.Operation.INVOKE_WORKFLOW, name, conversation_id=conversation_id, parent=CURRENT
            )
            kind = "workflow"
        elif is_node and name in self.agent_nodes and not already_inside:
            span = tel.start_invocation(
                sc.Operation.INVOKE_AGENT, name, conversation_id=conversation_id, parent=anchor
            )
            kind, agent_name = "agent", name
        elif is_node and name in self.workflow_nodes:
            span = tel.start_invocation(
                sc.Operation.INVOKE_WORKFLOW, name, conversation_id=conversation_id, parent=anchor
            )
            kind = "workflow"
        self._put(run_id, _Run(span, kind, span if span is not None else anchor, agent_name, conversation_id))

    @never_raise
    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        run = self._pop(run_id)
        if run and run.span is not None:
            self.telemetry.end_invocation(run.span)

    @never_raise
    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        run = self._pop(run_id)
        if run and run.span is not None:
            self.telemetry.end_invocation(run.span, error=None if _is_control_flow(error) else error)

    # ------------------------------------------------------------ chat models

    @never_raise
    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        meta = metadata or {}
        params = kwargs.get("invocation_params") or {}
        model = meta.get("ls_model_name") or params.get("model") or params.get("model_name")
        provider = PROVIDERS.get(str(meta.get("ls_provider", "")), str(meta.get("ls_provider") or "_OTHER"))
        parent = self._get(parent_run_id)
        system, inputs = _messages(messages[0] if messages else [])
        tel = self.telemetry
        span = tel.start_inference(
            model,
            provider,
            request_params={
                "temperature": meta.get("ls_temperature"),
                "max_tokens": meta.get("ls_max_tokens"),
                "stop_sequences": meta.get("ls_stop"),
            },
            input_messages=inputs if tel.captures_content else None,
            system_instructions=system if tel.captures_content else None,
            parent=parent.anchor if parent else CURRENT,
        )
        self._put(run_id, _Run(span, "chat", span, parent.agent_name if parent else None, None))

    @never_raise
    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        run = self._pop(run_id)
        if run is None or run.span is None:
            return
        generations = getattr(response, "generations", None) or [[]]
        generation = generations[0][0] if generations[0] else None
        message = getattr(generation, "message", None)
        metadata: Mapping[str, Any] = getattr(message, "response_metadata", None) or {}
        usage_metadata = getattr(message, "usage_metadata", None)
        finish = metadata.get("finish_reason") or metadata.get("stop_reason")
        output = None
        if message is not None and self.telemetry.captures_content:
            calls = [
                content.tool_call(c.get("id"), c.get("name", ""), c.get("args")) for c in message.tool_calls
            ]
            output = [content.assistant(_text(message) or None, tool_calls=calls, finish_reason=finish)]
        self.telemetry.end_inference(
            run.span,
            usage=Usage.from_langchain(usage_metadata) if usage_metadata else None,
            response_model=metadata.get("model_name") or metadata.get("model"),
            response_id=getattr(message, "id", None),
            finish_reasons=[str(finish)] if finish else None,
            output_messages=output,
        )

    @never_raise
    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        run = self._pop(run_id)
        if run and run.span is not None:
            self.telemetry.end_inference(run.span, error=error)

    # ------------------------------------------------------------------ tools

    @never_raise
    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        inputs: Any = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        parent = self._get(parent_run_id)
        target = next((name[len(p) :] for p in self.transfer_prefixes if name.startswith(p)), None)
        tel = self.telemetry
        span = tel.start_tool(
            name,
            call_id=kwargs.get("tool_call_id"),
            description=(serialized or {}).get("description"),
            agent_name=parent.agent_name if parent else None,
            arguments=(inputs if inputs is not None else input_str) if tel.captures_content else None,
            transfer_mode=sc.TransferMode.PASS_CONTROL if target else None,
            transfer_target=target,
            parent=parent.anchor if parent else CURRENT,
        )
        self._put(run_id, _Run(span, "tool", span, parent.agent_name if parent else None, None))

    @never_raise
    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        run = self._pop(run_id)
        if run is None or run.span is None:
            return
        goto = getattr(output, "goto", None)
        if goto:
            target = goto if isinstance(goto, str) else getattr(goto, "node", None) or str(goto)
            self.telemetry.mark_transfer(run.span, sc.TransferMode.PASS_CONTROL, str(target))
        error = "tool_error" if getattr(output, "status", None) == "error" else None
        result = _text(output) if hasattr(output, "content") else output
        self.telemetry.end_tool(run.span, result=None if goto else result, error=error)

    @never_raise
    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        run = self._pop(run_id)
        if run and run.span is not None:
            self.telemetry.end_tool(run.span, error=None if _is_control_flow(error) else error)
