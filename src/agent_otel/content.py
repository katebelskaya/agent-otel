"""Opt-in message content, shaped like the spec's JSON schemas (SPEC.md, section 5).

Content is off unless the user turns it on with OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT or the
`capture_content` setting. Builders here produce plain dicts and lists that the OpenTelemetry SDK records as
structured AnyValue attributes.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from . import semconv as sc

TRUNCATION_MARK = "...[truncated]"


class CaptureMode(StrEnum):
    NO_CONTENT = "NO_CONTENT"
    SPAN_ONLY = "SPAN_ONLY"
    EVENT_ONLY = "EVENT_ONLY"
    SPAN_AND_EVENT = "SPAN_AND_EVENT"


def resolve_capture_mode(
    setting: CaptureMode | str | bool | None = None, environ: Mapping[str, str] | None = None
) -> CaptureMode:
    """An explicit setting wins; otherwise the environment variable; an unknown value means no content."""
    if isinstance(setting, bool):
        return CaptureMode.SPAN_ONLY if setting else CaptureMode.NO_CONTENT
    if setting is None:
        env = os.environ if environ is None else environ
        setting = env.get(sc.CAPTURE_CONTENT_ENV, "")
    try:
        return CaptureMode(str(setting).strip().upper())
    except ValueError:
        return CaptureMode.NO_CONTENT


def on_spans(mode: CaptureMode) -> bool:
    return mode in (CaptureMode.SPAN_ONLY, CaptureMode.SPAN_AND_EVENT)


def text_part(text: str) -> dict[str, Any]:
    return {"type": "text", "content": text}


def tool_call(call_id: str | None, name: str, arguments: Any = None) -> dict[str, Any]:
    part: dict[str, Any] = {"type": "tool_call", "name": name}
    if call_id is not None:
        part["id"] = call_id
    if arguments is not None:
        part["arguments"] = arguments
    return part


def message(role: str, parts: Sequence[Mapping[str, Any]], **fields: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": role, "parts": [dict(part) for part in parts]}
    msg.update({key: value for key, value in fields.items() if value is not None})
    return msg


def user(text: str, name: str | None = None) -> dict[str, Any]:
    return message("user", [text_part(text)], name=name)


def system_instructions(text: str) -> list[dict[str, Any]]:
    return [text_part(text)]


def assistant(
    text: str | None = None,
    *,
    tool_calls: Sequence[Mapping[str, Any]] = (),
    reasoning: str | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    parts: list[Mapping[str, Any]] = []
    if reasoning:
        parts.append({"type": "reasoning", "content": reasoning})
    if text:
        parts.append(text_part(text))
    parts.extend(tool_calls)
    return message("assistant", parts, finish_reason=finish_reason)


def tool_result(call_id: str | None, response: Any) -> dict[str, Any]:
    part: dict[str, Any] = {"type": "tool_call_response", "response": response}
    if call_id is not None:
        part["id"] = call_id
    return message("tool", [part])


def to_any_value(value: Any) -> Any:
    """Convert a value into something the SDK accepts as an AnyValue attribute."""
    if value is None or isinstance(value, str | bool | int | float | bytes):
        return value
    if isinstance(value, Mapping):
        return {str(k): to_any_value(v) for k, v in value.items() if v is not None}
    if isinstance(value, list | tuple | set | frozenset):
        return [to_any_value(item) for item in value if item is not None]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return to_any_value(dump(mode="json"))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_any_value(dataclasses.asdict(value))
    return str(value)


def truncate(value: Any, max_chars: int | None) -> Any:
    """Shorten the text of `text` and `reasoning` parts; keep everything else and the structure."""
    if not max_chars:
        return value
    if isinstance(value, list):
        return [truncate(item, max_chars) for item in value]
    if isinstance(value, dict):
        result = {key: truncate(item, max_chars) for key, item in value.items()}
        text = result.get("content")
        if result.get("type") in ("text", "reasoning") and isinstance(text, str) and len(text) > max_chars:
            result["content"] = text[:max_chars] + TRUNCATION_MARK
        return result
    return value
