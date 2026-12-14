"""A scripted OpenAI Chat Completions endpoint on `httpx.MockTransport`.

SDKs that use the official `openai` client (the OpenAI Agents SDK, Microsoft Agent Framework) then run their
real code paths offline: request building, response parsing, usage reporting, tool-call handling.

    mock = MockChatCompletions({"gpt-6-luna": [completion("gpt-6-luna", content="Hi", prompt_tokens=12)]})
    client = mock.async_client()
"""

from __future__ import annotations

import importlib
import itertools
import json
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from typing import Any

_ids = itertools.count(1)

Response = Mapping[str, Any] | Callable[[dict[str, Any]], Mapping[str, Any]]


def completion(
    model: str,
    *,
    content: str | None = None,
    tool_calls: Iterable[tuple[str, str, Mapping[str, Any]]] = (),
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    finish_reason: str | None = None,
    response_id: str | None = None,
) -> dict[str, Any]:
    """A Chat Completions response body, as the API returns it."""
    calls = [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(dict(args))}}
        for call_id, name, args in tool_calls
    ]
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {
        "id": response_id or f"chatcmpl-mock-{next(_ids)}",
        "object": "chat.completion",
        "created": 1_765_400_000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason or ("tool_calls" if calls else "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


class MockChatCompletions:
    """Answers POST /chat/completions from a script: one list, or one list per requested model."""

    base_url = "https://mock-openai.invalid/v1"

    def __init__(self, script: Iterable[Response] | Mapping[str, Iterable[Response]] = ()):
        self._by_model: dict[str, deque[Response]] | None = None
        self._queue: deque[Response] = deque()
        if isinstance(script, Mapping):
            self._by_model = {model: deque(items) for model, items in script.items()}
        else:
            self._queue = deque(script)
        self.requests: list[dict[str, Any]] = []

    def remaining(self) -> int:
        if self._by_model is not None:
            return sum(len(queue) for queue in self._by_model.values())
        return len(self._queue)

    def handle(self, request: Any) -> Any:
        http = _http_module()
        body = json.loads(request.content or b"{}")
        self.requests.append(body)
        queue = self._queue if self._by_model is None else self._by_model.get(body.get("model", ""), deque())
        if not queue:
            message = f"mock script has no response left for model {body.get('model')!r}"
            return http.Response(500, json={"error": {"message": message, "type": "mock_error"}})
        item = queue.popleft()
        payload = dict(item(body) if callable(item) else item)
        if body.get("stream"):
            return http.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(payload))
        return http.Response(200, json=payload)

    def async_client(self) -> Any:
        """An `openai.AsyncOpenAI` client whose HTTP calls go to this script."""
        from openai import AsyncOpenAI

        http = _http_module()
        return AsyncOpenAI(
            api_key="sk-mock-key",
            base_url=self.base_url,
            http_client=http.AsyncClient(transport=http.MockTransport(self.handle)),
            max_retries=0,
        )


def _sse(payload: dict[str, Any]) -> bytes:
    """The completion as server-sent events: content and tool-call deltas, a finish chunk, a usage chunk."""
    choice = payload["choices"][0]
    message = choice["message"]
    base = {key: payload[key] for key in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
    delta: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(message["tool_calls"])]
    chunks = [
        base | {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        base | {"choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
        base | {"choices": [], "usage": payload["usage"]},
    ]
    events = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks] + ["data: [DONE]\n\n"]
    return "".join(events).encode()


def _http_module() -> Any:
    """The HTTP library the installed `openai` client is built on: `httpx2` for openai 3.x, else `httpx`."""
    try:
        return importlib.import_module("httpx2")
    except ImportError:
        return importlib.import_module("httpx")
