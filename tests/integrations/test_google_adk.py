"""A11: Google ADK, run offline with a scripted Gemini model and the agent-otel plugin."""

from __future__ import annotations

import pytest

pytest.importorskip("google.adk")

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.adk.tools.agent_tool import AgentTool
from google.genai import types
from opentelemetry.trace import StatusCode

from agent_otel import semconv as sc
from agent_otel.integrations.google_adk import AgentOtelPlugin
from agent_otel.testing import capture
from agent_otel.testing.gemini_mock import ScriptedGeminiLlm, gemini_response


def get_weather(city: str, day: str) -> dict:
    """Forecast for a city on a day."""
    return {"forecast": "sunny", "high_c": 24, "city": city, "day": day}


def list_events(city: str) -> dict:
    """Open-air events in a city this weekend."""
    return {"events": ["street market", "river concert"], "city": city}


def find_museum_hours(city: str) -> dict:
    """Opening hours of the main museums."""
    raise RuntimeError("upstream timeout")


async def run(agent, cap, text="Plan a sunny Saturday in Lisbon", session_id="session-7"):
    runner = InMemoryRunner(agent=agent, app_name="trip_helper", plugins=[AgentOtelPlugin(cap.telemetry)])
    await runner.session_service.create_session(
        app_name="trip_helper", user_id="user-1", session_id=session_id
    )
    events = []
    async for event in runner.run_async(
        user_id="user-1",
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text=text)]),
    ):
        events.append(event)
    return events


async def test_transfer_then_tools():
    cap = capture()
    planner = LlmAgent(
        name="planner",
        description="Plans trips.",
        model=ScriptedGeminiLlm(
            model="gemini-4-hydrogen",
            responses=[
                gemini_response(
                    "gemini-4-hydrogen",
                    calls=[
                        ("fc-w1", "get_weather", {"city": "Lisbon", "day": "Saturday"}),
                        ("fc-e1", "list_events", {"city": "Lisbon"}),
                    ],
                    prompt_tokens=1200,
                    candidates_tokens=40,
                    thoughts_tokens=150,
                    cached_tokens=800,
                ),
                gemini_response(
                    "gemini-4-hydrogen",
                    text="Sunny Saturday: market, then the concert.",
                    prompt_tokens=1400,
                    candidates_tokens=90,
                ),
            ],
        ),
        tools=[get_weather, list_events],
    )
    triage = LlmAgent(
        name="triage",
        description="Routes requests.",
        model=ScriptedGeminiLlm(
            model="gemini-3.8-flash",
            responses=[
                gemini_response(
                    "gemini-3.8-flash",
                    calls=[("fc-t1", "transfer_to_agent", {"agent_name": "planner"})],
                    prompt_tokens=640,
                    candidates_tokens=11,
                ),
            ],
        ),
        sub_agents=[planner],
    )
    events = await run(triage, cap)
    assert any("Sunny Saturday" in (part.text or "") for e in events if e.content for part in e.content.parts)

    root = cap.span("invoke_runner trip_helper")
    assert root.parent is None
    assert root.attributes[sc.GEN_AI_CONVERSATION_ID] == "session-7"
    assert cap.child_names(root) == ["invoke_agent triage"]

    triage_span = cap.span("invoke_agent triage")
    assert triage_span.attributes[sc.GEN_AI_AGENT_DESCRIPTION] == "Routes requests."
    assert cap.child_names(triage_span) == [
        "generate_content gemini-3.8-flash",
        "execute_tool transfer_to_agent",
        "invoke_agent planner",
    ]
    transfer = cap.span("execute_tool transfer_to_agent").attributes
    assert transfer[sc.GEN_AI_TRANSFER_MODE] == "pass_control"
    assert transfer[sc.GEN_AI_TRANSFER_TARGET_NAME] == "planner"
    assert transfer[sc.GEN_AI_TOOL_CALL_ID] == "fc-t1"

    planner_span = cap.span("invoke_agent planner")
    names = cap.child_names(planner_span)
    assert names[0] == names[-1] == "generate_content gemini-4-hydrogen"
    assert sorted(names[1:-1]) == ["execute_tool get_weather", "execute_tool list_events"]

    flash = cap.span("generate_content gemini-3.8-flash").attributes
    assert flash[sc.GEN_AI_PROVIDER_NAME] == "gcp.gemini"
    assert flash[sc.GEN_AI_OPERATION_NAME] == "generate_content"
    thinking = cap.spans_named("generate_content gemini-4-hydrogen")[0].attributes
    assert thinking[sc.GEN_AI_USAGE_OUTPUT_TOKENS] == 190  # candidates + thoughts
    assert thinking[sc.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 150
    assert thinking[sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 800
    assert thinking[sc.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    # 400 uncached * 1.50 + 800 cached * 0.075 + 190 out * 7.50, per 1M
    assert thinking[sc.COST_TOTAL_USD] == pytest.approx(0.002085)

    assert root.attributes[sc.GEN_AI_USAGE_INPUT_TOKENS] == 640 + 1200 + 1400
    assert root.attributes[sc.INFERENCE_COUNT] == 3
    assert cap.findings() == []


async def test_agent_tool_nests_the_sub_agent():
    cap = capture()
    expert = LlmAgent(
        name="weather_expert",
        description="Answers weather questions.",
        model=ScriptedGeminiLlm(
            model="gemini-3.6-flash",
            responses=[
                gemini_response(
                    "gemini-3.6-flash", text="Sunny, 24 C.", prompt_tokens=80, candidates_tokens=6
                )
            ],
        ),
    )
    planner = LlmAgent(
        name="planner",
        model=ScriptedGeminiLlm(
            model="gemini-4-hydrogen",
            responses=[
                gemini_response(
                    "gemini-4-hydrogen",
                    calls=[("fc-x1", "weather_expert", {"request": "Sunny?"})],
                    prompt_tokens=300,
                    candidates_tokens=12,
                ),
                gemini_response(
                    "gemini-4-hydrogen", text="Go to the beach.", prompt_tokens=360, candidates_tokens=9
                ),
            ],
        ),
        tools=[AgentTool(agent=expert)],
    )
    await run(planner, cap, text="Beach on Saturday?")

    ask = cap.span("execute_tool weather_expert")
    assert ask.attributes[sc.GEN_AI_TRANSFER_MODE] == "return_to_caller"
    assert ask.attributes[sc.GEN_AI_TRANSFER_TARGET_NAME] == "weather_expert"
    assert cap.child_names(ask) == ["invoke_agent weather_expert"]
    assert cap.spans_named("invoke_runner trip_helper")  # one runner span: the nested run is not reported
    assert len(cap.spans_named("invoke_runner trip_helper")) == 1
    assert cap.span("invoke_agent planner").attributes[sc.INFERENCE_COUNT] == 3
    assert cap.findings() == []


async def test_tool_error_marks_tool_agent_and_runner():
    cap = capture()
    planner = LlmAgent(
        name="planner",
        model=ScriptedGeminiLlm(
            model="gemini-4-hydrogen",
            responses=[
                gemini_response(
                    "gemini-4-hydrogen",
                    calls=[("fc-m1", "find_museum_hours", {"city": "Lisbon"})],
                    prompt_tokens=200,
                    candidates_tokens=8,
                ),
            ],
        ),
        tools=[find_museum_hours],
    )
    with pytest.raises(RuntimeError, match="upstream timeout"):
        await run(planner, cap, text="Museum hours?")

    failed = cap.span("execute_tool find_museum_hours")
    assert failed.status.status_code == StatusCode.ERROR
    assert failed.attributes[sc.ERROR_TYPE] == "RuntimeError"
    assert cap.findings() == []
