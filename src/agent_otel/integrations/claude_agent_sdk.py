"""Claude Agent SDK: trace a query's message stream; hooks make tool timing exact.

    tracer = ClaudeAgentTracer(telemetry, agent_name="trip-planner")
    options = tracer.with_hooks(ClaudeAgentOptions(...))      # optional: PreToolUse / PostToolUse timing
    async for message in tracer.trace(query(prompt=..., options=options)):
        ...

The agent loop runs in the Claude Code CLI, another process, so the query is an `invoke_agent` CLIENT span.
Inside it (SPEC.md, section 3.1): one `chat {model}` span per API message id (the CLI sends one stream message
per content block, all with the same id and usage), one `execute_tool` span per `tool_use` block, and for
the sub-agent tool (`Task` or `Agent`) a `return_to_caller` transfer with the sub-agent's own `invoke_agent`
span holding the messages whose `parent_tool_use_id` points at it.

The tracer records each message's arrival time and writes the spans with those timestamps when the stream
ends, so the tree nests exactly even though the work happened elsewhere. Model-call start times are the
arrival time of the previous event in the same agent: an estimate, as the stream does not say when the CLI
sent the request. Tool times come from the hooks when installed, otherwise from message arrival.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from collections.abc import AsyncIterable, AsyncIterator, Iterable
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from opentelemetry.trace import Span, SpanKind

from .. import content
from .. import semconv as sc
from ..telemetry import CURRENT, GenAITelemetry
from ..usage import Usage
from . import never_raise

_anonymous = itertools.count(1)


@dataclass
class _Call:
    message_id: str
    model: str
    start_ns: int
    end_ns: int
    usage: dict[str, Any] | None = None
    stop_reason: str | None = None
    parts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _Tool:
    tool_use_id: str
    name: str
    arguments: Any
    start_ns: int
    end_ns: int | None = None
    error: str | None = None
    result: Any = None
    subagent: str | None = None


@dataclass
class _Scope:
    name: str
    start_ns: int
    last_ns: int
    calls: list[_Call] = field(default_factory=list)
    tools: list[_Tool] = field(default_factory=list)


def _text_of(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in value)
    return "" if value is None else str(value)


class _Run:
    """The state of one traced query."""

    def __init__(self, tracer: ClaudeAgentTracer, start_ns: int):
        self.tracer = tracer
        self.start_ns = start_ns
        self.end_ns: int | None = None
        self.model: str | None = None
        self.session_id: str | None = None
        self.result: Any = None
        self.scopes: dict[str | None, _Scope] = {None: _Scope(tracer.agent_name, start_ns, start_ns)}
        self.tools: dict[str, tuple[_Tool, str | None]] = {}

    def scope(self, key: str | None, now: int) -> _Scope:
        if key not in self.scopes:
            self.scopes[key] = _Scope("subagent", now, now)
        return self.scopes[key]

    def observe(self, message: Any, now: int) -> None:
        kind = type(message).__name__
        self.end_ns = now
        if kind == "SystemMessage" or isinstance(getattr(message, "data", None), dict):
            data = getattr(message, "data", None) or {}
            if getattr(message, "subtype", None) == "init":
                self.model = data.get("model") or self.model
                self.session_id = data.get("session_id") or self.session_id
        if kind == "AssistantMessage":
            self._assistant(message, now)
        elif kind == "UserMessage":
            self._user(message, now)
        elif kind == "ResultMessage":
            self.result = message
            self.session_id = getattr(message, "session_id", None) or self.session_id

    def _assistant(self, message: Any, now: int) -> None:
        key = getattr(message, "parent_tool_use_id", None)
        scope = self.scope(key, now)
        self.session_id = getattr(message, "session_id", None) or self.session_id
        message_id = getattr(message, "message_id", None) or f"anonymous-{next(_anonymous)}"
        call = scope.calls[-1] if scope.calls and scope.calls[-1].message_id == message_id else None
        if call is None:
            call = _Call(message_id, getattr(message, "model", "") or "", scope.last_ns, now)
            scope.calls.append(call)
        call.end_ns = now
        call.usage = getattr(message, "usage", None) or call.usage
        call.stop_reason = getattr(message, "stop_reason", None) or call.stop_reason
        for block in getattr(message, "content", None) or []:
            block_kind = type(block).__name__
            if block_kind == "TextBlock":
                call.parts.append(content.text_part(block.text))
            elif block_kind == "ToolUseBlock":
                call.parts.append(content.tool_call(block.id, block.name, block.input))
                subagent = None
                if block.name in self.tracer.subagent_tools:
                    subagent = str((block.input or {}).get("subagent_type") or "subagent")
                    self.scopes[block.id] = _Scope(subagent, now, now)
                tool = _Tool(block.id, block.name, block.input, now, subagent=subagent)
                scope.tools.append(tool)
                self.tools[block.id] = (tool, key)
        scope.last_ns = now

    def _user(self, message: Any, now: int) -> None:
        blocks = getattr(message, "content", None)
        if not isinstance(blocks, list):
            return
        for block in blocks:
            if type(block).__name__ != "ToolResultBlock":
                continue
            entry = self.tools.get(block.tool_use_id)
            if entry is None:
                continue
            tool, key = entry
            tool.end_ns = now
            tool.result = _text_of(block.content)
            if block.is_error:
                tool.error = "tool_error"
            self.scope(key, now).last_ns = now

    # ----------------------------------------------------------------- output

    def emit(self, error: BaseException | None) -> None:
        tel = self.tracer.telemetry
        end_ns = max(self.end_ns or time.time_ns(), self.start_ns)
        root = tel.start_invocation(
            sc.Operation.INVOKE_AGENT,
            self.tracer.agent_name,
            kind=SpanKind.CLIENT,
            provider=sc.Provider.ANTHROPIC,
            request_model=self.model,
            conversation_id=self.session_id,
            parent=CURRENT,
            start_time=self.start_ns,
        )
        self._emit_scope(self.scopes[None], root, (self.start_ns, end_ns))
        attributes: dict[str, Any] = {}
        failure: BaseException | str | None = error
        if self.result is not None:
            cost = getattr(self.result, "total_cost_usd", None)
            if cost is not None:
                attributes[sc.COST_REPORTED_USD] = float(cost)
            if failure is None and getattr(self.result, "is_error", False):
                failure = str(getattr(self.result, "subtype", None) or "claude_error")
        tel.end_invocation(root, error=failure, attributes=attributes, end_time=end_ns)

    def _emit_scope(self, scope: _Scope, parent: Span, window: tuple[int, int]) -> None:
        tel = self.tracer.telemetry
        low, high = window

        def clamp(start: int, end: int | None) -> tuple[int, int]:
            start = min(max(start, low), high)
            return start, min(max(end if end is not None else high, start), high)

        items: list[_Call | _Tool] = [*scope.calls, *scope.tools]
        for item in sorted(items, key=lambda i: i.start_ns):
            if isinstance(item, _Call):
                start, end = clamp(item.start_ns, item.end_ns)
                span = tel.start_inference(
                    item.model or None, sc.Provider.ANTHROPIC, parent=parent, start_time=start
                )
                output = None
                if tel.captures_content and item.parts:
                    output = [content.message("assistant", item.parts, finish_reason=item.stop_reason)]
                tel.end_inference(
                    span,
                    usage=Usage.from_anthropic(item.usage) if item.usage else None,
                    response_model=item.model or None,
                    response_id=item.message_id if not item.message_id.startswith("anonymous-") else None,
                    finish_reasons=[item.stop_reason] if item.stop_reason else None,
                    output_messages=output,
                    end_time=end,
                )
                continue
            hooks = self.tracer.hook_times(item.tool_use_id)
            start = max(hooks.get("start", item.start_ns), item.start_ns)
            start, end = clamp(start, hooks.get("end", item.end_ns))
            error = item.error or hooks.get("error")
            span = tel.start_tool(
                item.name,
                call_id=item.tool_use_id,
                agent_name=scope.name,
                arguments=item.arguments,
                transfer_mode=sc.TransferMode.RETURN_TO_CALLER if item.subagent else None,
                transfer_target=item.subagent,
                parent=parent,
                start_time=start,
            )
            if item.subagent and item.tool_use_id in self.scopes:
                sub = tel.start_invocation(
                    sc.Operation.INVOKE_AGENT, item.subagent, parent=span, start_time=start
                )
                self._emit_scope(self.scopes[item.tool_use_id], sub, (start, end))
                tel.end_invocation(sub, end_time=end)
            tel.end_tool(span, result=item.result, error=error, end_time=end)


class ClaudeAgentTracer:
    """Traces Claude Agent SDK queries. One tracer can serve many queries; each `trace()` call is one run."""

    def __init__(
        self,
        telemetry: GenAITelemetry | None = None,
        *,
        agent_name: str = "claude-code",
        subagent_tools: Iterable[str] = ("Task", "Agent"),
    ):
        self.telemetry = telemetry or GenAITelemetry()
        self.agent_name = agent_name
        self.subagent_tools = frozenset(subagent_tools)
        self._hooks: dict[str, dict[str, Any]] = {}
        self._lock = Lock()

    def hook_times(self, tool_use_id: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._hooks.get(tool_use_id, {}))

    def _record(self, tool_use_id: str | None, **values: Any) -> None:
        if not tool_use_id:
            return
        with self._lock:
            self._hooks.setdefault(tool_use_id, {}).update(values)

    # Hooks return an empty output, which the SDK reads as "no decision": they observe, never steer.

    async def _pre_tool(self, input_data: Any, tool_use_id: str | None, context: Any) -> Any:
        self._record(tool_use_id or (input_data or {}).get("tool_use_id"), start=time.time_ns())
        return {}

    async def _post_tool(self, input_data: Any, tool_use_id: str | None, context: Any) -> Any:
        self._record(tool_use_id or (input_data or {}).get("tool_use_id"), end=time.time_ns())
        return {}

    async def _post_tool_failure(self, input_data: Any, tool_use_id: str | None, context: Any) -> Any:
        self._record(
            tool_use_id or (input_data or {}).get("tool_use_id"), end=time.time_ns(), error="tool_error"
        )
        return {}

    def with_hooks(self, options: Any) -> Any:
        """A copy of `ClaudeAgentOptions` with PreToolUse, PostToolUse and PostToolUseFailure hooks added."""
        from claude_agent_sdk import HookMatcher

        hooks = {event: list(matchers) for event, matchers in (options.hooks or {}).items()}
        for event, callback in (
            ("PreToolUse", self._pre_tool),
            ("PostToolUse", self._post_tool),
            ("PostToolUseFailure", self._post_tool_failure),
        ):
            hooks.setdefault(event, []).append(HookMatcher(matcher=None, hooks=[callback]))
        return dataclasses.replace(options, hooks=hooks)

    async def trace(self, messages: AsyncIterable[Any]) -> AsyncIterator[Any]:
        """Yield every message unchanged; write the run's spans when the stream ends."""
        run = _Run(self, time.time_ns())
        error: BaseException | None = None
        try:
            async for message in messages:
                never_raise(run.observe)(message, time.time_ns())
                yield message
        except GeneratorExit:  # the caller stopped reading: not a failure of the run
            raise
        except BaseException as exc:
            error = exc
            raise
        finally:
            never_raise(run.emit)(error)
