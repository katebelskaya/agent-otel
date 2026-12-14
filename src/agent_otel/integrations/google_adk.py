"""Google ADK: a Runner plugin that writes GenAI spans from ADK's callbacks.

    runner = InMemoryRunner(agent=root_agent, app_name="trip_helper", plugins=[AgentOtelPlugin(telemetry)])

Mapping (SPEC.md, section 3.1): a run -> `invoke_runner {app}`; an `LlmAgent` -> `invoke_agent`; a workflow
agent (sequential, parallel, loop) -> `invoke_workflow`; a model call -> `generate_content {model}`; a tool
call -> `execute_tool`. `transfer_to_agent` gets the `pass_control` transfer refinement and an `AgentTool` the
`return_to_caller` one. The nested run an `AgentTool` starts is an implementation detail: it gets no runner
span, and its agent attaches under the tool span.

ADK runs a sub-agent inside its parent's run, so after a transfer the sub-agent's span is a child of the
agent that transferred. ADK's own OpenTelemetry spans go to the global tracer provider and are unaffected.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from google.adk.plugins.base_plugin import BasePlugin
from opentelemetry.trace import Span

from .. import content
from .. import semconv as sc
from ..telemetry import CURRENT, GenAITelemetry
from ..usage import Usage
from . import never_raise

_WORKFLOW_AGENTS = {"SequentialAgent", "ParallelAgent", "LoopAgent"}
_CONFIG_PARAMS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "max_output_tokens": "max_tokens",
    "stop_sequences": "stop_sequences",
    "seed": "seed",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
}


@dataclass
class _Invocation:
    runner: Span | None
    # An AgentTool's nested run has no runner span of its own; its top agent belongs under the tool span.
    root_parent: Any
    # Kept in start order: a model or tool callback names only its agent, and the latest open agent with
    # that name is the one running it.
    agents: list[tuple[str, Span]] = field(default_factory=list)
    # A stack per agent: ADK gives no id that pairs a model response with its request.
    models: dict[str, list[Span]] = field(default_factory=dict)


def _provider(model: str) -> str:
    name = model.lower()
    if name.startswith(("openai/", "gpt-")):
        return sc.Provider.OPENAI
    if name.startswith(("anthropic/", "claude")):
        return sc.Provider.ANTHROPIC
    if "gemini" in name:
        vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")
        return sc.Provider.GCP_VERTEX_AI if vertex else sc.Provider.GCP_GEMINI
    return sc.Provider.GCP_GEN_AI


def _contents(contents: Any) -> list[dict[str, Any]]:
    """google.genai Content objects -> the conventions' message structure."""
    messages: list[dict[str, Any]] = []
    for item in contents or []:
        role = {"model": "assistant"}.get(
            getattr(item, "role", None) or "user", getattr(item, "role", "user")
        )
        parts: list[dict[str, Any]] = []
        for part in getattr(item, "parts", None) or []:
            if getattr(part, "text", None):
                parts.append(content.text_part(part.text))
            elif getattr(part, "function_call", None):
                call = part.function_call
                parts.append(content.tool_call(call.id, call.name or "", dict(call.args or {})))
            elif getattr(part, "function_response", None):
                response = part.function_response
                parts.append({"type": "tool_call_response", "id": response.id, "response": response.response})
        messages.append(content.message(role, parts))
    return messages


class AgentOtelPlugin(BasePlugin):  # type: ignore[misc]
    """ADK plugin: every callback returns None, so it never changes what the agents do."""

    def __init__(self, telemetry: GenAITelemetry | None = None, *, name: str = "agent_otel"):
        super().__init__(name=name)
        self.telemetry = telemetry or GenAITelemetry()
        self._invocations: dict[str, _Invocation] = {}
        # Keyed by the function call id, so parallel tool calls each end on their own span.
        self._tools: dict[str, tuple[Span, str | None, str | None]] = {}
        # Lets the nested run of an AgentTool find the tool span it belongs under.
        self._agent_tools: dict[tuple[str, str], Span] = {}
        self._lock = Lock()

    # ------------------------------------------------------------------- runs

    @never_raise
    async def before_run_callback(self, *, invocation_context: Any) -> None:
        invocation_id = invocation_context.invocation_id
        parent_invocation = getattr(invocation_context, "_parent_invocation_id", None)
        agent = getattr(invocation_context, "agent", None)
        with self._lock:
            tool_span = (
                self._agent_tools.get((parent_invocation, getattr(agent, "name", "")))
                if parent_invocation
                else None
            )
        if tool_span is not None:
            self._invocations[invocation_id] = _Invocation(None, tool_span)
            return
        session = getattr(invocation_context, "session", None)
        app_name = (
            getattr(invocation_context, "app_name", None) or getattr(session, "app_name", None) or "adk"
        )
        runner = self.telemetry.start_invocation(
            sc.Operation.INVOKE_RUNNER,
            app_name,
            conversation_id=getattr(session, "id", None),
            parent=CURRENT,
        )
        self._invocations[invocation_id] = _Invocation(runner, runner)

    @never_raise
    async def after_run_callback(self, *, invocation_context: Any) -> None:
        invocation = self._invocations.pop(invocation_context.invocation_id, None)
        if invocation is None:
            return
        for _agent, span in reversed(invocation.agents):  # anything still open after an error
            self.telemetry.end_invocation(span)
        if invocation.runner is not None:
            self.telemetry.end_invocation(invocation.runner)

    @never_raise
    async def on_run_error_callback(self, *, invocation_context: Any, error: Exception) -> None:
        invocation = self._invocations.pop(invocation_context.invocation_id, None)
        if invocation is None:
            return
        for _agent, span in reversed(invocation.agents):
            self.telemetry.end_invocation(span, error=error)
        if invocation.runner is not None:
            self.telemetry.end_invocation(invocation.runner, error=error)

    # ----------------------------------------------------------------- agents

    def _agent_parent(self, invocation: _Invocation, agent: Any) -> Any:
        """The nearest open span of an ancestor in ADK's agent tree; else the invocation's root parent.

        Agents are matched by name: ADK requires unique names in a tree and may pass copies to callbacks.
        """
        ancestors: list[str] = []
        node = getattr(agent, "parent_agent", None)
        while node is not None:
            ancestors.append(node.name)
            node = getattr(node, "parent_agent", None)
        for ancestor in ancestors:
            for open_name, span in reversed(invocation.agents):
                if open_name == ancestor:
                    return span
        if not ancestors and invocation.agents:
            return invocation.agents[-1][1]  # no tree links: ADK runs it inside the agent still open
        return invocation.root_parent

    def _agent_span(self, invocation: _Invocation | None, agent_name: str) -> Any:
        if invocation is None:
            return CURRENT
        for open_name, span in reversed(invocation.agents):
            if open_name == agent_name:
                return span
        return invocation.root_parent

    @never_raise
    async def before_agent_callback(self, *, agent: Any, callback_context: Any) -> None:
        invocation = self._invocations.get(callback_context.invocation_id)
        if invocation is None:
            return
        workflow = type(agent).__name__ in _WORKFLOW_AGENTS
        model = getattr(agent, "model", None)
        model_name = model if isinstance(model, str) else getattr(model, "model", None)
        span = self.telemetry.start_invocation(
            sc.Operation.INVOKE_WORKFLOW if workflow else sc.Operation.INVOKE_AGENT,
            agent.name,
            description=getattr(agent, "description", None) or None,
            request_model=None if workflow else model_name or None,
            conversation_id=getattr(getattr(callback_context, "session", None), "id", None),
            parent=self._agent_parent(invocation, agent),
        )
        invocation.agents.append((agent.name, span))

    @never_raise
    async def after_agent_callback(self, *, agent: Any, callback_context: Any) -> None:
        self._close_agent(callback_context.invocation_id, agent, None)

    @never_raise
    async def on_agent_error_callback(self, *, agent: Any, callback_context: Any, error: Exception) -> None:
        self._close_agent(callback_context.invocation_id, agent, error)

    def _close_agent(self, invocation_id: str, agent: Any, error: Exception | None) -> None:
        invocation = self._invocations.get(invocation_id)
        if invocation is None:
            return
        for index in range(len(invocation.agents) - 1, -1, -1):
            if invocation.agents[index][0] == agent.name:
                _agent, span = invocation.agents.pop(index)
                self.telemetry.end_invocation(span, error=error)
                return

    # ----------------------------------------------------------------- models

    @never_raise
    async def before_model_callback(self, *, callback_context: Any, llm_request: Any) -> None:
        invocation = self._invocations.get(callback_context.invocation_id)
        model = getattr(llm_request, "model", None) or ""
        config = getattr(llm_request, "config", None)
        params = {
            target: getattr(config, source, None)
            for source, target in _CONFIG_PARAMS.items()
            if config is not None
        }
        tel = self.telemetry
        capture = tel.captures_content
        instruction = getattr(config, "system_instruction", None) if capture else None
        span = tel.start_inference(
            model or None,
            _provider(model),
            operation=sc.Operation.GENERATE_CONTENT,
            request_params=params,
            input_messages=_contents(getattr(llm_request, "contents", None)) if capture else None,
            system_instructions=[content.text_part(str(instruction))] if instruction else None,
            parent=self._agent_span(invocation, callback_context.agent_name),
        )
        if invocation is not None:
            invocation.models.setdefault(callback_context.agent_name, []).append(span)

    def _pop_model(self, callback_context: Any) -> Span | None:
        invocation = self._invocations.get(callback_context.invocation_id)
        if invocation is None:
            return None
        stack = invocation.models.get(callback_context.agent_name) or []
        return stack.pop() if stack else None

    @never_raise
    async def after_model_callback(self, *, callback_context: Any, llm_response: Any) -> None:
        if getattr(llm_response, "partial", False):
            return  # a streamed chunk; the final response ends the span
        span = self._pop_model(callback_context)
        if span is None:
            return
        finish = getattr(llm_response, "finish_reason", None)
        finish_name = getattr(finish, "name", None) or (str(finish) if finish else None)
        error_code = getattr(llm_response, "error_code", None)
        output = None
        if self.telemetry.captures_content and getattr(llm_response, "content", None) is not None:
            output = _contents([llm_response.content])
            for message in output:
                if finish_name:
                    message["finish_reason"] = finish_name.lower()
        usage = getattr(llm_response, "usage_metadata", None)
        self.telemetry.end_inference(
            span,
            usage=Usage.from_gemini(usage) if usage is not None else None,
            response_model=getattr(llm_response, "model_version", None),
            finish_reasons=[finish_name.lower()] if finish_name else None,
            output_messages=output,
            error=str(error_code) if error_code else None,
        )

    @never_raise
    async def on_model_error_callback(
        self, *, callback_context: Any, llm_request: Any, error: Exception
    ) -> None:
        span = self._pop_model(callback_context)
        if span is not None:
            self.telemetry.end_inference(span, error=error)

    # ------------------------------------------------------------------ tools

    @staticmethod
    def _tool_key(tool: Any, tool_context: Any) -> str:
        call_id = getattr(tool_context, "function_call_id", None)
        return call_id or f"{tool_context.invocation_id}:{tool.name}:{id(tool_context)}"

    @never_raise
    async def before_tool_callback(self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any) -> None:
        invocation_id = tool_context.invocation_id
        invocation = self._invocations.get(invocation_id)
        mode: str | None = None
        target: str | None = None
        if tool.name == "transfer_to_agent":
            mode, target = sc.TransferMode.PASS_CONTROL, tool_args.get("agent_name")
        elif type(tool).__name__ == "AgentTool":
            mode, target = (
                sc.TransferMode.RETURN_TO_CALLER,
                getattr(getattr(tool, "agent", None), "name", None),
            )
        span = self.telemetry.start_tool(
            tool.name,
            call_id=getattr(tool_context, "function_call_id", None),
            description=getattr(tool, "description", None) or None,
            agent_name=tool_context.agent_name,
            arguments=tool_args,
            transfer_mode=mode,
            transfer_target=target,
            parent=self._agent_span(invocation, tool_context.agent_name),
        )
        agent_tool = target if mode == sc.TransferMode.RETURN_TO_CALLER else None
        with self._lock:
            self._tools[self._tool_key(tool, tool_context)] = (span, invocation_id, agent_tool)
            if agent_tool:
                self._agent_tools[(invocation_id, agent_tool)] = span

    def _pop_tool(self, tool: Any, tool_context: Any) -> Span | None:
        with self._lock:
            entry = self._tools.pop(self._tool_key(tool, tool_context), None)
            if entry is None:
                return None
            span, invocation_id, agent_tool = entry
            if agent_tool and invocation_id:
                self._agent_tools.pop((invocation_id, agent_tool), None)
        return span

    @never_raise
    async def after_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any, result: Any
    ) -> None:
        span = self._pop_tool(tool, tool_context)
        if span is not None:
            self.telemetry.end_tool(span, result=result)

    @never_raise
    async def on_tool_error_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any, error: Exception
    ) -> None:
        span = self._pop_tool(tool, tool_context)
        if span is not None:
            self.telemetry.end_tool(span, error=error)
