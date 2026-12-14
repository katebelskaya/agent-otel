"""A fake Claude Code CLI for the Claude Agent SDK: a `Transport` that plays a script.

The SDK runs unchanged: it sends `initialize` with its hook callback ids, writes the prompt, parses every
stream-json message and answers hook callbacks. The script is a list of stream-json messages (built with
the helpers below) and `hook(...)` steps, which make the fake CLI call the SDK's registered hooks.

    transport = FakeClaudeCLI([system_init(...), assistant(...), hook("PreToolUse", ...), ...])
    async for message in query(prompt="...", options=options, transport=transport): ...
"""

from __future__ import annotations

import asyncio
import itertools
import json
from collections.abc import AsyncIterator, Iterable, Mapping
from typing import Any

from claude_agent_sdk import Transport

_request_ids = itertools.count(1)


def system_init(session_id: str, model: str, tools: Iterable[str] = ()) -> dict[str, Any]:
    return {
        "type": "system",
        "subtype": "init",
        "session_id": session_id,
        "model": model,
        "tools": list(tools),
        "cwd": "/workspace",
        "permissionMode": "default",
    }


def assistant(
    message_id: str,
    model: str,
    blocks: Iterable[Mapping[str, Any]],
    *,
    usage: Mapping[str, int] | None = None,
    stop_reason: str | None = None,
    session_id: str = "session-mock",
    parent_tool_use_id: str | None = None,
) -> dict[str, Any]:
    """One stream-json assistant message; the CLI sends one per content block, all with the same id."""
    return {
        "type": "assistant",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [dict(block) for block in blocks],
            "stop_reason": stop_reason,
            "usage": dict(usage or {}),
        },
        "parent_tool_use_id": parent_tool_use_id,
        "session_id": session_id,
    }


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def tool_use(tool_use_id: str, name: str, tool_input: Mapping[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": tool_use_id, "name": name, "input": dict(tool_input)}


def tool_result(
    tool_use_id: str,
    result: str,
    *,
    is_error: bool = False,
    session_id: str = "session-mock",
    parent_tool_use_id: str | None = None,
) -> dict[str, Any]:
    return {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": tool_use_id, "content": result, "is_error": is_error}
            ],
        },
        "parent_tool_use_id": parent_tool_use_id,
        "session_id": session_id,
    }


def result(
    session_id: str,
    *,
    usage: Mapping[str, int],
    total_cost_usd: float,
    num_turns: int,
    text_result: str = "",
    duration_ms: int = 4200,
) -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": "success",
        "duration_ms": duration_ms,
        "duration_api_ms": duration_ms - 600,
        "is_error": False,
        "num_turns": num_turns,
        "session_id": session_id,
        "stop_reason": "end_turn",
        "total_cost_usd": total_cost_usd,
        "usage": dict(usage),
        "result": text_result,
    }


def hook(
    event: str,
    tool_use_id: str,
    tool_name: str,
    tool_input: Mapping[str, Any] | None = None,
    *,
    tool_response: Any = None,
    session_id: str = "session-mock",
) -> dict[str, Any]:
    """A script step: the fake CLI calls every SDK hook registered for `event`."""
    data: dict[str, Any] = {
        "hook_event_name": event,
        "session_id": session_id,
        "transcript_path": "/tmp/transcript.jsonl",
        "cwd": "/workspace",
        "tool_name": tool_name,
        "tool_input": dict(tool_input or {}),
        "tool_use_id": tool_use_id,
    }
    if tool_response is not None:
        data["tool_response"] = tool_response
    return {"type": "_hook", "event": event, "tool_use_id": tool_use_id, "input": data}


class FakeClaudeCLI(Transport):
    """Plays a stream-json script once the prompt arrives; answers the control protocol."""

    def __init__(self, script: Iterable[Mapping[str, Any]]):
        self.script = [dict(step) for step in script]
        self.written: list[dict[str, Any]] = []
        self.hook_calls: list[tuple[str, str]] = []
        self._out: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._hooks: dict[str, list[str]] = {}
        self._answers: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._player: asyncio.Task[None] | None = None
        self._ready = False

    async def connect(self) -> None:
        self._ready = True

    def is_ready(self) -> bool:
        return self._ready

    async def write(self, data: str) -> None:
        for line in data.splitlines():
            if not line.strip():
                continue
            message = json.loads(line)
            self.written.append(message)
            kind = message.get("type")
            if kind == "control_request":
                await self._answer_control(message)
            elif kind == "control_response":
                response = message.get("response", {})
                future = self._answers.pop(response.get("request_id", ""), None)
                if future is not None and not future.done():
                    future.set_result(response)
            elif kind == "user" and self._player is None:
                self._player = asyncio.create_task(self._play())

    async def _answer_control(self, message: dict[str, Any]) -> None:
        request = message.get("request", {})
        body: dict[str, Any] = {}
        if request.get("subtype") == "initialize":
            for event, matchers in (request.get("hooks") or {}).items():
                self._hooks[event] = [
                    cid for matcher in matchers for cid in matcher.get("hookCallbackIds", [])
                ]
            body = {"commands": [], "hook_on_failure_supported": True}
        await self._out.put(
            {
                "type": "control_response",
                "response": {"subtype": "success", "request_id": message["request_id"], "response": body},
            }
        )

    async def _play(self) -> None:
        loop = asyncio.get_running_loop()
        for step in self.script:
            if step.get("type") != "_hook":
                await self._out.put(step)
                await asyncio.sleep(0.002)  # let the SDK and the consumer see one message at a time
                continue
            for callback_id in self._hooks.get(step["event"], []):
                request_id = f"cli_req_{next(_request_ids)}"
                future: asyncio.Future[dict[str, Any]] = loop.create_future()
                self._answers[request_id] = future
                self.hook_calls.append((step["event"], step["tool_use_id"]))
                await self._out.put(
                    {
                        "type": "control_request",
                        "request_id": request_id,
                        "request": {
                            "subtype": "hook_callback",
                            "callback_id": callback_id,
                            "input": step["input"],
                            "tool_use_id": step["tool_use_id"],
                        },
                    }
                )
                await asyncio.wait_for(future, timeout=5)
        await self._out.put(None)

    def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        return self._read()

    async def _read(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            message = await self._out.get()
            if message is None:
                return
            yield message

    async def end_input(self) -> None:
        return None

    async def close(self) -> None:
        if self._player is not None and not self._player.done():
            self._player.cancel()
        self._ready = False
