"""OpenAI Agents SDK: a `TracingProcessor` that turns the SDK's own trace into GenAI spans.

    from agent_otel.integrations.openai_agents import instrument_openai_agents
    instrument_openai_agents(telemetry)             # replaces the SDK's default exporter
    instrument_openai_agents(telemetry, replace=False)   # keeps it and adds this processor

Mapping (SPEC.md, section 3.1): trace -> `invoke_runner {workflow_name}`, agent -> `invoke_agent`,
generation and response -> `chat {model}`, function -> `execute_tool`, handoff -> `execute_tool
transfer_to_*` with the transfer refinement, an agent inside a function span -> a `return_to_caller` transfer.
Task, turn and custom spans only group other spans and produce none.
"""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass
from threading import Lock
from typing import Any
from urllib.parse import urlsplit

from opentelemetry.trace import Span

from .. import content
from .. import semconv as sc
from ..telemetry import GenAITelemetry
from ..usage import Usage
from . import never_raise

try:  # the SDK is optional: the processor base class exists only when it is installed
    from agents.tracing import TracingProcessor as _ProcessorBase
except ImportError:  # pragma: no cover - exercised only without the extra
    _ProcessorBase = object  # type: ignore[assignment,misc]

_REQUEST_KEYS = {"temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty", "seed"}


@dataclass
class _Entry:
    span: Span | None  # None: the SDK span only groups others (task, turn, custom)
    kind: str
    # Kept for grouping spans too, so a child can walk up to the nearest span that exists.
    up: _Entry | None
    agent_name: str | None

    def emitted(self) -> _Entry | None:
        """This entry, or the nearest ancestor entry that produced an OpenTelemetry span."""
        entry: _Entry | None = self
        while entry is not None and entry.span is None:
            entry = entry.up
        return entry


def _handoff_tool_name(agent_name: str) -> str:
    try:
        from agents.util import _transforms

        return _transforms.transform_string_function_style(f"transfer_to_{agent_name}")
    except Exception:  # pragma: no cover - fallback when the helper moves
        return re.sub(r"[^a-zA-Z0-9]", "_", f"transfer_to_{agent_name}").lower()


def _error_type(error: Any) -> str | None:
    if not error:
        return None
    message = error.get("message") if isinstance(error, dict) else getattr(error, "message", None)
    return str(message or "agents_sdk_error")


def _server(model_config: Any) -> tuple[str | None, int | None]:
    base_url = model_config.get("base_url") if isinstance(model_config, dict) else None
    if not base_url:
        return None, None
    parts = urlsplit(str(base_url))
    return parts.hostname, parts.port


def _chat_messages(items: Any) -> list[dict[str, Any]]:
    """Chat Completions style messages -> the conventions' message structure."""
    messages: list[dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "user"))
        parts: list[dict[str, Any]] = []
        text = item.get("content")
        if isinstance(text, str) and text:
            parts.append(content.text_part(text))
        elif isinstance(text, list):
            parts.extend(content.text_part(str(p.get("text", ""))) for p in text if isinstance(p, dict))
        for call in item.get("tool_calls") or []:
            function = call.get("function", {})
            arguments = function.get("arguments")
            with contextlib.suppress(ValueError):
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            parts.append(content.tool_call(call.get("id"), str(function.get("name")), arguments))
        if role == "tool":
            messages.append(content.tool_result(item.get("tool_call_id"), text))
            continue
        messages.append(content.message(role, parts))
    return messages


class OpenAIAgentsProcessor(_ProcessorBase):  # type: ignore[misc,valid-type]
    """Receives the SDK's spans and writes GenAI spans through a GenAITelemetry."""

    def __init__(self, telemetry: GenAITelemetry | None = None):
        self.telemetry = telemetry or GenAITelemetry()
        self._entries: dict[str, _Entry] = {}
        self._lock = Lock()

    # ---------------------------------------------------------------- traces

    @never_raise
    def on_trace_start(self, trace: Any) -> None:
        span = self.telemetry.start_invocation(
            sc.Operation.INVOKE_RUNNER,
            trace.name or "Agent workflow",
            conversation_id=getattr(trace, "group_id", None),
            parent=None,
        )
        with self._lock:
            self._entries[trace.trace_id] = _Entry(span, "runner", None, None)

    @never_raise
    def on_trace_end(self, trace: Any) -> None:
        with self._lock:
            entry = self._entries.pop(trace.trace_id, None)
        if entry and entry.span is not None:
            self.telemetry.end_invocation(entry.span)

    # ----------------------------------------------------------------- spans

    def _up(self, span: Any) -> _Entry | None:
        with self._lock:
            entry = self._entries.get(span.parent_id) if span.parent_id else None
            return entry if entry is not None else self._entries.get(span.trace_id)

    @never_raise
    def on_span_start(self, span: Any) -> None:
        data = span.span_data
        kind = data.type
        up = self._up(span)
        parent_entry = up.emitted() if up else None
        parent = parent_entry.span if parent_entry else None
        agent_name = up.agent_name if up else None
        tel = self.telemetry
        otel: Span | None = None

        if kind == "agent":
            otel = tel.start_invocation(sc.Operation.INVOKE_AGENT, data.name, parent=parent)
            agent_name = data.name
            if parent_entry and parent_entry.kind == "function" and parent_entry.span is not None:
                tel.mark_transfer(parent_entry.span, sc.TransferMode.RETURN_TO_CALLER, data.name)
        elif kind == "generation":
            config = data.model_config if isinstance(data.model_config, dict) else {}
            address, port = _server(config)
            otel = tel.start_inference(
                data.model,
                sc.Provider.OPENAI,
                request_params={key: config[key] for key in _REQUEST_KEYS if config.get(key) is not None},
                input_messages=_chat_messages(data.input) if tel.captures_content else None,
                server_address=address,
                server_port=port,
                parent=parent,
            )
        elif kind == "response":
            otel = tel.start_inference(None, sc.Provider.OPENAI, parent=parent)
        elif kind == "function":
            otel = tel.start_tool(
                data.name,
                agent_name=agent_name,
                tool_type="extension" if getattr(data, "mcp_data", None) else "function",
                parent=parent,
            )
        elif kind == "handoff":
            otel = tel.start_tool("handoff", agent_name=agent_name, parent=parent)
        elif kind == "guardrail":
            otel = tel.start_span(f"guardrail {data.name}", parent=parent)

        with self._lock:
            self._entries[span.span_id] = _Entry(otel, kind, up, agent_name)

    @never_raise
    def on_function_tool_call_id(self, span: Any, call_id: str) -> None:
        with self._lock:
            entry = self._entries.get(span.span_id)
        if entry and entry.span is not None:
            entry.span.set_attribute(sc.GEN_AI_TOOL_CALL_ID, call_id)

    @never_raise
    def on_span_end(self, span: Any) -> None:
        with self._lock:
            entry = self._entries.pop(span.span_id, None)
        if entry is None or entry.span is None:
            return
        data = span.span_data
        otel = entry.span
        error = _error_type(span.error)
        tel = self.telemetry

        if entry.kind == "agent":
            tel.end_invocation(otel, error=error)
        elif entry.kind == "generation":
            if data.model and otel.is_recording():
                tel.set_request_model(otel, data.model)
            output = _chat_messages(data.output) if tel.captures_content else None
            tel.end_inference(
                otel,
                usage=Usage.from_openai_responses(data.usage) if data.usage else None,
                output_messages=output,
                error=error,
            )
        elif entry.kind == "response":
            self._end_response(otel, data, error)
        elif entry.kind == "function":
            tel.end_tool(otel, result=data.output, error=error)
        elif entry.kind == "handoff":
            target = data.to_agent
            if target:
                tool = _handoff_tool_name(target)
                otel.update_name(f"execute_tool {tool}")
                otel.set_attribute(sc.GEN_AI_TOOL_NAME, tool)
                tel.mark_transfer(otel, sc.TransferMode.PASS_CONTROL, target)
            tel.end_tool(otel, error=error)
        elif entry.kind == "guardrail":
            tel.end_span(
                otel, error=error, attributes={"agent_otel.guardrail.triggered": bool(data.triggered)}
            )

    def _end_response(self, otel: Span, data: Any, error: str | None) -> None:
        response = data.response
        model = getattr(response, "model", None)
        if model:
            self.telemetry.set_request_model(otel, model)
        usage_source = getattr(response, "usage", None) or data.usage
        status = getattr(response, "status", None)
        self.telemetry.end_inference(
            otel,
            usage=Usage.from_openai_responses(usage_source) if usage_source else None,
            response_model=model,
            response_id=getattr(response, "id", None),
            finish_reasons=[status] if status else None,
            error=error,
        )

    def shutdown(self) -> None:
        return None

    def force_flush(self) -> None:
        return None


def instrument_openai_agents(
    telemetry: GenAITelemetry | None = None, *, replace: bool = True
) -> OpenAIAgentsProcessor:
    """Register the processor with the SDK. `replace=True` drops the SDK's default exporter to OpenAI."""
    from agents.tracing import add_trace_processor, set_trace_processors

    processor = OpenAIAgentsProcessor(telemetry)
    if replace:
        set_trace_processors([processor])
    else:
        add_trace_processor(processor)
    return processor
