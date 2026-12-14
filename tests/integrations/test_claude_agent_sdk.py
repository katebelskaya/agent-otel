"""A12: the Claude Agent SDK, run offline against a fake Claude Code CLI transport."""

from __future__ import annotations

import pytest

pytest.importorskip("claude_agent_sdk")

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query
from opentelemetry.trace import SpanKind, StatusCode

from agent_otel import semconv as sc
from agent_otel.integrations.claude_agent_sdk import ClaudeAgentTracer
from agent_otel.testing import capture
from agent_otel.testing.claude_mock import (
    FakeClaudeCLI,
    assistant,
    hook,
    result,
    system_init,
    text,
    tool_result,
    tool_use,
)

SESSION = "session-abc"
SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"
USAGE_1 = {
    "input_tokens": 12,
    "cache_read_input_tokens": 1800,
    "cache_creation_input_tokens": 300,
    "output_tokens": 85,
}


def trip_script() -> list[dict]:
    task_input = {"subagent_type": "event-scout", "description": "Find events", "prompt": "Events in Lisbon?"}
    return [
        system_init(SESSION, SONNET, tools=["get_weather", "Task"]),
        # One API response, sent as two stream messages (one per content block) with the same id.
        assistant("msg_1", SONNET, [text("Checking the forecast.")], usage=USAGE_1, session_id=SESSION),
        assistant(
            "msg_1",
            SONNET,
            [tool_use("toolu_1", "get_weather", {"city": "Lisbon"})],
            usage=USAGE_1,
            stop_reason="tool_use",
            session_id=SESSION,
        ),
        hook("PreToolUse", "toolu_1", "get_weather", {"city": "Lisbon"}, session_id=SESSION),
        hook(
            "PostToolUse",
            "toolu_1",
            "get_weather",
            {"city": "Lisbon"},
            tool_response="sunny",
            session_id=SESSION,
        ),
        tool_result("toolu_1", "Saturday: sunny, 24 C", session_id=SESSION),
        assistant(
            "msg_2",
            SONNET,
            [tool_use("toolu_2", "Task", task_input)],
            usage={"input_tokens": 40, "cache_read_input_tokens": 2100, "output_tokens": 60},
            stop_reason="tool_use",
            session_id=SESSION,
        ),
        hook("PreToolUse", "toolu_2", "Task", task_input, session_id=SESSION),
        # The sub-agent's messages carry the Task call's id as parent_tool_use_id.
        assistant(
            "msg_3",
            HAIKU,
            [tool_use("toolu_3", "list_events", {"city": "Lisbon"})],
            usage={"input_tokens": 900, "output_tokens": 30},
            stop_reason="tool_use",
            session_id=SESSION,
            parent_tool_use_id="toolu_2",
        ),
        tool_result(
            "toolu_3", "street market; river concert", session_id=SESSION, parent_tool_use_id="toolu_2"
        ),
        assistant(
            "msg_4",
            HAIKU,
            [text("Two open-air events.")],
            usage={"input_tokens": 980, "output_tokens": 25},
            stop_reason="end_turn",
            session_id=SESSION,
            parent_tool_use_id="toolu_2",
        ),
        hook(
            "PostToolUse",
            "toolu_2",
            "Task",
            task_input,
            tool_response="Two open-air events.",
            session_id=SESSION,
        ),
        tool_result("toolu_2", "Two open-air events.", session_id=SESSION),
        assistant(
            "msg_5",
            SONNET,
            [text("Sunny Saturday: market, then the concert.")],
            usage={"input_tokens": 120, "cache_read_input_tokens": 2300, "output_tokens": 140},
            stop_reason="end_turn",
            session_id=SESSION,
        ),
        result(
            SESSION,
            usage={"input_tokens": 2052, "output_tokens": 340},
            total_cost_usd=0.0124,
            num_turns=3,
            text_result="Sunny Saturday: market, then the concert.",
        ),
    ]


async def run(cap, script, *, hooks=True):
    tracer = ClaudeAgentTracer(cap.telemetry, agent_name="trip-planner")
    options = ClaudeAgentOptions(model=SONNET)
    if hooks:
        options = tracer.with_hooks(options)
    transport = FakeClaudeCLI(script)
    messages = [
        m
        async for m in tracer.trace(
            query(prompt="Plan Saturday in Lisbon", options=options, transport=transport)
        )
    ]
    return messages, transport


async def test_main_agent_tools_and_sub_agent():
    cap = capture()
    messages, transport = await run(cap, trip_script())
    assert isinstance(messages[-1], ResultMessage)
    assert ("PreToolUse", "toolu_1") in transport.hook_calls  # the SDK registered and ran the hooks

    root = cap.span("invoke_agent trip-planner")
    assert root.kind == SpanKind.CLIENT
    assert root.parent is None
    assert root.attributes[sc.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert root.attributes[sc.GEN_AI_CONVERSATION_ID] == SESSION
    assert root.attributes[sc.GEN_AI_REQUEST_MODEL] == SONNET
    assert root.attributes[sc.COST_REPORTED_USD] == pytest.approx(0.0124)
    assert cap.child_names(root) == [
        f"chat {SONNET}",
        "execute_tool get_weather",
        f"chat {SONNET}",
        "execute_tool Task",
        f"chat {SONNET}",
    ]

    split = cap.spans_named(f"chat {SONNET}")[0].attributes  # msg_1: one span for two stream messages
    assert split[sc.GEN_AI_RESPONSE_ID] == "msg_1"
    assert split[sc.GEN_AI_USAGE_INPUT_TOKENS] == 12 + 1800 + 300
    assert split[sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 1800
    assert split[sc.GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS] == 300
    assert split[sc.GEN_AI_RESPONSE_FINISH_REASONS] == ("tool_use",)
    # 12 * 2.00 + 300 * 2.50 + 1800 * 0.10 + 85 * 10.00, per 1M
    assert split[sc.COST_TOTAL_USD] == pytest.approx(0.001804)

    task = cap.span("execute_tool Task")
    assert task.attributes[sc.GEN_AI_TRANSFER_MODE] == "return_to_caller"
    assert task.attributes[sc.GEN_AI_TRANSFER_TARGET_NAME] == "event-scout"
    assert cap.child_names(task) == ["invoke_agent event-scout"]
    scout = cap.span("invoke_agent event-scout")
    assert scout.kind == SpanKind.INTERNAL
    assert cap.child_names(scout) == [f"chat {HAIKU}", "execute_tool list_events", f"chat {HAIKU}"]

    weather = cap.span("execute_tool get_weather")
    assert weather.attributes[sc.GEN_AI_TOOL_CALL_ID] == "toolu_1"
    assert weather.attributes[sc.GEN_AI_AGENT_NAME] == "trip-planner"
    assert cap.span("execute_tool list_events").attributes[sc.GEN_AI_AGENT_NAME] == "event-scout"

    assert root.attributes[sc.INFERENCE_COUNT] == 5
    assert root.attributes[sc.TOOL_COUNT] == 3
    for span in cap.spans:  # children sit inside their parents' time windows
        parent = cap.parent(span)
        if parent is not None:
            assert parent.start_time <= span.start_time <= span.end_time <= parent.end_time, span.name
    assert cap.findings() == []


async def test_hook_times_bound_the_tool_span():
    cap = capture()
    await run(cap, trip_script())
    weather = cap.span("execute_tool get_weather")
    chat = cap.spans_named(f"chat {SONNET}")[0]
    assert weather.start_time >= chat.end_time  # PreToolUse fires after the model asked for the tool


async def test_without_hooks_and_with_a_failed_tool():
    cap = capture()
    script = [
        system_init(SESSION, SONNET),
        assistant(
            "msg_1",
            SONNET,
            [tool_use("toolu_9", "find_museum_hours", {"city": "Lisbon"})],
            usage={"input_tokens": 300, "output_tokens": 20},
            stop_reason="tool_use",
            session_id=SESSION,
        ),
        tool_result("toolu_9", "upstream timeout", is_error=True, session_id=SESSION),
        assistant(
            "msg_2",
            SONNET,
            [text("Museum hours are not available.")],
            usage={"input_tokens": 340, "output_tokens": 12},
            stop_reason="end_turn",
            session_id=SESSION,
        ),
        result(SESSION, usage={"input_tokens": 640, "output_tokens": 32}, total_cost_usd=0.001, num_turns=2),
    ]
    await run(cap, script, hooks=False)
    failed = cap.span("execute_tool find_museum_hours")
    assert failed.status.status_code == StatusCode.ERROR
    assert failed.attributes[sc.ERROR_TYPE] == "tool_error"
    assert cap.span("invoke_agent trip-planner").status.status_code == StatusCode.UNSET
    assert cap.findings() == []
