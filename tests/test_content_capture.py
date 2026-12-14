"""A6: message content is off by default and follows the spec's structure when on."""

from __future__ import annotations

import pytest

from agent_otel import content
from agent_otel import semconv as sc
from agent_otel.testing import capture

MESSAGES = [content.user("Plan a sunny Saturday in Lisbon")]
INSTRUCTIONS = content.system_instructions("You are a travel planner.")


def record_call(tel):
    span = tel.start_inference(
        "gpt-4o-mini", "openai", input_messages=MESSAGES, system_instructions=INSTRUCTIONS
    )
    output = [
        content.assistant(
            tool_calls=[content.tool_call("call_1", "get_weather", {"city": "Lisbon"})],
            finish_reason="tool_calls",
        )
    ]
    tel.end_inference(span, output_messages=output)
    tool = tel.start_tool("get_weather", call_id="call_1", arguments={"city": "Lisbon"})
    tel.end_tool(tool, result={"forecast": "sunny", "high_c": 24})


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(sc.CAPTURE_CONTENT_ENV, raising=False)
    cap = capture()
    record_call(cap.telemetry)
    for span in cap.spans:
        assert not (set(span.attributes) & sc.CONTENT_ATTRIBUTES)
    assert cap.findings() == []


@pytest.mark.parametrize("value", ["SPAN_ONLY", "span_and_event", " Span_Only "])
def test_on_through_environment(monkeypatch, value):
    monkeypatch.setenv(sc.CAPTURE_CONTENT_ENV, value)
    cap = capture()
    record_call(cap.telemetry)
    chat = cap.span("chat gpt-4o-mini").attributes
    messages = chat[sc.GEN_AI_INPUT_MESSAGES]
    assert messages[0]["role"] == "user"
    assert messages[0]["parts"][0] == {"type": "text", "content": "Plan a sunny Saturday in Lisbon"}
    assert chat[sc.GEN_AI_SYSTEM_INSTRUCTIONS][0]["content"] == "You are a travel planner."
    out = chat[sc.GEN_AI_OUTPUT_MESSAGES][0]
    assert out["role"] == "assistant"
    assert out["finish_reason"] == "tool_calls"
    call = out["parts"][0]
    assert call["type"] == "tool_call"
    assert call["name"] == "get_weather"
    assert call["arguments"]["city"] == "Lisbon"
    tool = cap.span("execute_tool get_weather").attributes
    assert tool[sc.GEN_AI_TOOL_CALL_ARGUMENTS]["city"] == "Lisbon"
    assert tool[sc.GEN_AI_TOOL_CALL_RESULT]["forecast"] == "sunny"
    assert cap.findings(capture_content=True) == []


@pytest.mark.parametrize("value", ["EVENT_ONLY", "NO_CONTENT", "yes-please", ""])
def test_values_that_keep_spans_clean(monkeypatch, value):
    monkeypatch.setenv(sc.CAPTURE_CONTENT_ENV, value)
    cap = capture()
    record_call(cap.telemetry)
    assert sc.GEN_AI_INPUT_MESSAGES not in cap.span("chat gpt-4o-mini").attributes


def test_explicit_setting_wins_over_environment(monkeypatch):
    monkeypatch.setenv(sc.CAPTURE_CONTENT_ENV, "NO_CONTENT")
    cap = capture(capture_content=True)
    record_call(cap.telemetry)
    assert sc.GEN_AI_INPUT_MESSAGES in cap.span("chat gpt-4o-mini").attributes


def test_truncation_keeps_structure():
    cap = capture(capture_content="SPAN_ONLY", max_content_chars=10)
    record_call(cap.telemetry)
    part = cap.span("chat gpt-4o-mini").attributes[sc.GEN_AI_INPUT_MESSAGES][0]["parts"][0]
    assert part["type"] == "text"
    assert part["content"] == "Plan a sun...[truncated]"


def test_message_helpers_follow_the_schema():
    assert content.user("hi") == {"role": "user", "parts": [{"type": "text", "content": "hi"}]}
    assert content.tool_result("c1", {"ok": True}) == {
        "role": "tool",
        "parts": [{"type": "tool_call_response", "id": "c1", "response": {"ok": True}}],
    }
    assistant = content.assistant("done", finish_reason="stop")
    assert assistant == {
        "role": "assistant",
        "parts": [{"type": "text", "content": "done"}],
        "finish_reason": "stop",
    }
    assert content.system_instructions("be brief") == [{"type": "text", "content": "be brief"}]
