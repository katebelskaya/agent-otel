"""Microsoft Agent Framework: agent, chat and function middleware that write GenAI spans.

    agent = Agent(client=client, name="planner", tools=[...], middleware=agent_otel_middleware(telemetry))

Mapping (SPEC.md, section 3.1): an agent run -> `invoke_agent {name}`; a chat-client call -> `chat {model}`
with the client's provider name; a function call -> `execute_tool {name}`. A function named `handoff_to_*`
gets the `pass_control` transfer refinement; an agent that runs inside a function span (`agent.as_tool()`)
turns that span into a `return_to_caller` transfer. Workflows are out of scope for v0.1.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from threading import Lock
from typing import Any

from agent_framework import AgentMiddleware, ChatMiddleware, FunctionMiddleware
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Span

from .. import content
from .. import semconv as sc
from ..telemetry import GenAITelemetry
from ..usage import Usage

_current_agent: ContextVar[str | None] = ContextVar("agent_otel_maf_agent", default=None)
_open_tools: dict[int, Span] = {}
_open_tools_lock = Lock()
_OPTION_PARAMS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "max_tokens": "max_tokens",
    "seed": "seed",
    "stop": "stop_sequences",
    "frequency_penalty": "frequency_penalty",
    "presence_penalty": "presence_penalty",
}


def _value(item: Any) -> Any:
    return getattr(item, "value", item)


def _text(result: Any) -> Any:
    """Function results arrive as a list of Content items; keep their text."""
    if isinstance(result, list):
        texts = [getattr(item, "text", None) for item in result]
        if all(isinstance(t, str) for t in texts):
            return "".join(t for t in texts if t)
    return result


def _messages(messages: Sequence[Any]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages or []:
        role = str(_value(getattr(message, "role", "user")) or "user")
        text = getattr(message, "text", None)
        converted.append(content.message(role, [content.text_part(text)] if text else []))
    return converted


def _on_stream_end(context: Any, finish: Callable[[Any], None]) -> bool:
    """For a streamed run, call `finish` once with the final response (or None if the stream is dropped).

    Returns False for a run that is not streamed, so the caller finishes at once.
    """
    results = getattr(context, "stream_result_hooks", None)
    if not getattr(context, "stream", False) or not isinstance(results, list):
        return False
    done = Lock()

    def once(result: Any) -> None:
        if done.acquire(blocking=False):
            finish(result)

    def on_result(response: Any) -> Any:
        once(response)
        return response

    results.append(on_result)
    cleanups = getattr(context, "stream_cleanup_hooks", None)
    if isinstance(cleanups, list):
        cleanups.append(lambda: once(None))
    return True


class _AgentSpans(AgentMiddleware):  # type: ignore[misc]
    def __init__(self, telemetry: GenAITelemetry):
        self.telemetry = telemetry

    async def process(self, context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        agent = context.agent
        name = getattr(agent, "name", None) or "agent"
        current = trace.get_current_span()
        with _open_tools_lock:
            calling_tool = _open_tools.get(current.get_span_context().span_id)
        if calling_tool is not None:
            self.telemetry.mark_transfer(calling_tool, sc.TransferMode.RETURN_TO_CALLER, name)
        session = getattr(context, "session", None)
        span = self.telemetry.start_invocation(
            sc.Operation.INVOKE_AGENT,
            name,
            agent_id=getattr(agent, "id", None),
            description=getattr(agent, "description", None),
            conversation_id=getattr(session, "session_id", None) if session is not None else None,
        )
        token = otel_context.attach(trace.set_span_in_context(span))
        agent_token = _current_agent.set(name)
        try:
            await call_next()
        except BaseException as exc:
            self.telemetry.end_invocation(span, error=exc)
            raise
        finally:
            _current_agent.reset(agent_token)
            otel_context.detach(token)
        if not _on_stream_end(context, lambda _result: self.telemetry.end_invocation(span)):
            self.telemetry.end_invocation(span)


class _ChatSpans(ChatMiddleware):  # type: ignore[misc]
    def __init__(self, telemetry: GenAITelemetry):
        self.telemetry = telemetry

    async def process(self, context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        client = context.client
        options = dict(context.options or {})
        provider = getattr(client, "OTEL_PROVIDER_NAME", None)
        model = options.get("model") or getattr(client, "model", None)
        tel = self.telemetry
        instructions = options.get("instructions") if tel.captures_content else None
        span = tel.start_inference(
            model,
            provider if provider and provider != "unknown" else "_OTHER",
            request_params={target: options.get(source) for source, target in _OPTION_PARAMS.items()},
            input_messages=_messages(context.messages) if tel.captures_content else None,
            system_instructions=content.system_instructions(str(instructions)) if instructions else None,
        )
        token = otel_context.attach(trace.set_span_in_context(span))
        try:
            await call_next()
        except BaseException as exc:
            tel.end_inference(span, error=exc)
            raise
        finally:
            otel_context.detach(token)

        def finish(result: Any) -> None:
            reason = _value(getattr(result, "finish_reason", None))
            usage = getattr(result, "usage_details", None)
            output = None
            if tel.captures_content and result is not None:
                text = [content.text_part(getattr(result, "text", "") or "")]
                output = [content.message("assistant", text, finish_reason=str(reason) if reason else None)]
            tel.end_inference(
                span,
                usage=Usage.from_agent_framework(usage) if usage else None,
                response_model=getattr(result, "model", None),
                response_id=getattr(result, "response_id", None),
                finish_reasons=[str(reason)] if reason else None,
                output_messages=output,
            )

        if not _on_stream_end(context, finish):
            finish(context.result)


class _FunctionSpans(FunctionMiddleware):  # type: ignore[misc]
    def __init__(self, telemetry: GenAITelemetry, transfer_prefixes: Sequence[str]):
        self.telemetry = telemetry
        self.transfer_prefixes = tuple(transfer_prefixes)

    async def process(self, context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        function = context.function
        name = getattr(function, "name", None) or "function"
        target = next((name[len(p) :] for p in self.transfer_prefixes if name.startswith(p)), None)
        metadata = getattr(context, "metadata", None) or {}
        tel = self.telemetry
        span = tel.start_tool(
            name,
            call_id=metadata.get("call_id"),
            description=getattr(function, "description", None) or None,
            agent_name=_current_agent.get(),
            arguments=context.arguments,
            transfer_mode=sc.TransferMode.PASS_CONTROL if target else None,
            transfer_target=target,
        )
        span_id = span.get_span_context().span_id
        with _open_tools_lock:
            _open_tools[span_id] = span
        token = otel_context.attach(trace.set_span_in_context(span))
        try:
            await call_next()
        except BaseException as exc:
            tel.end_tool(span, error=exc)
            raise
        finally:
            otel_context.detach(token)
            with _open_tools_lock:
                _open_tools.pop(span_id, None)
        tel.end_tool(span, result=_text(context.result))


def agent_otel_middleware(
    telemetry: GenAITelemetry | None = None,
    *,
    transfer_prefixes: Sequence[str] = ("handoff_to_", "transfer_to_"),
) -> list[Any]:
    """Agent, chat and function middleware for `Agent(middleware=...)`."""
    tel = telemetry or GenAITelemetry()
    return [_AgentSpans(tel), _ChatSpans(tel), _FunctionSpans(tel, transfer_prefixes)]
