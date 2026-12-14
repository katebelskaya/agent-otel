"""A13: Microsoft Agent Framework, its real OpenAI client against a scripted Chat Completions endpoint."""

from __future__ import annotations

import pytest

pytest.importorskip("agent_framework")
pytest.importorskip("agent_framework_openai")

from agent_framework import Agent
from agent_framework.openai import OpenAIChatCompletionClient
from opentelemetry.trace import SpanKind, StatusCode

from agent_otel import semconv as sc
from agent_otel.integrations.agent_framework import agent_otel_middleware
from agent_otel.testing import capture
from agent_otel.testing.openai_mock import MockChatCompletions, completion


def get_weather(city: str, day: str) -> str:
    """Forecast for a city on a day."""
    return f"{day} in {city}: sunny, 24 C"


def list_events(city: str) -> str:
    """Open-air events in a city this weekend."""
    return "Street market on Saturday morning; river concert in the evening"


def handoff_to_planner(reason: str) -> str:
    """Hand the conversation to the planner agent."""
    return "Transferred to planner"


def find_museum_hours(city: str) -> str:
    """Opening hours of the main museums."""
    raise RuntimeError("upstream timeout")


def make_agent(cap, mock, name, model, tools, **kwargs):
    client = OpenAIChatCompletionClient(model=model, async_client=mock.async_client())
    return Agent(
        client=client,
        name=name,
        instructions=f"You are the {name}.",
        tools=tools,
        middleware=agent_otel_middleware(cap.telemetry),
        **kwargs,
    )


async def test_agent_with_tools():
    cap = capture()
    mock = MockChatCompletions(
        [
            completion(
                "gpt-5.6-terra",
                tool_calls=[
                    ("call_w1", "get_weather", {"city": "Lisbon", "day": "Saturday"}),
                    ("call_e1", "list_events", {"city": "Lisbon"}),
                ],
                prompt_tokens=1000,
                completion_tokens=50,
                cached_tokens=512,
            ),
            completion(
                "gpt-5.6-terra",
                content="Sunny Saturday: market, then the concert.",
                prompt_tokens=1200,
                completion_tokens=90,
            ),
        ]
    )
    planner = make_agent(
        cap, mock, "planner", "gpt-5.6-terra", [get_weather, list_events], description="Plans trips"
    )
    session = planner.create_session(session_id="session-9")
    response = await planner.run("Plan a sunny Saturday in Lisbon", session=session)
    assert "Sunny Saturday" in response.text

    agent = cap.span("invoke_agent planner")
    assert agent.kind == SpanKind.INTERNAL
    assert agent.parent is None
    assert agent.attributes[sc.GEN_AI_AGENT_DESCRIPTION] == "Plans trips"
    assert agent.attributes[sc.GEN_AI_CONVERSATION_ID] == "session-9"
    assert agent.attributes[sc.GEN_AI_AGENT_ID]
    names = cap.child_names(agent)
    assert names[0] == names[-1] == "chat gpt-5.6-terra"
    assert sorted(names[1:-1]) == ["execute_tool get_weather", "execute_tool list_events"]

    chat = cap.spans_named("chat gpt-5.6-terra")[0].attributes
    assert chat[sc.GEN_AI_PROVIDER_NAME] == "openai"
    assert chat[sc.GEN_AI_RESPONSE_ID].startswith("chatcmpl-mock")
    assert chat[sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 512
    assert chat[sc.GEN_AI_RESPONSE_FINISH_REASONS] == ("tool_calls",)
    # 488 uncached * 2.00 + 512 cached * 0.20 + 50 out * 12.00, per 1M
    assert chat[sc.COST_TOTAL_USD] == pytest.approx(0.0016784)

    weather = cap.span("execute_tool get_weather").attributes
    assert weather[sc.GEN_AI_TOOL_CALL_ID] == "call_w1"
    assert weather[sc.GEN_AI_AGENT_NAME] == "planner"
    assert weather[sc.GEN_AI_TOOL_DESCRIPTION] == "Forecast for a city on a day."
    assert agent.attributes[sc.GEN_AI_USAGE_INPUT_TOKENS] == 2200
    assert agent.attributes[sc.INFERENCE_COUNT] == 2
    assert cap.findings() == []


async def test_handoff_function_is_a_transfer():
    cap = capture()
    mock = MockChatCompletions(
        [
            completion(
                "gpt-5.6-luna",
                tool_calls=[("call_h1", "handoff_to_planner", {"reason": "trip planning"})],
                prompt_tokens=300,
                completion_tokens=15,
            ),
            completion(
                "gpt-5.6-luna",
                content="The planner will take it from here.",
                prompt_tokens=340,
                completion_tokens=12,
            ),
        ]
    )
    triage = make_agent(cap, mock, "triage", "gpt-5.6-luna", [handoff_to_planner])
    await triage.run("Plan my Saturday")
    handoff = cap.span("execute_tool handoff_to_planner").attributes
    assert handoff[sc.GEN_AI_TRANSFER_MODE] == "pass_control"
    assert handoff[sc.GEN_AI_TRANSFER_TARGET_NAME] == "planner"
    assert cap.findings() == []


async def test_agent_as_tool_and_tool_error():
    cap = capture()
    mock = MockChatCompletions(
        {
            "gpt-5.6-terra": [
                completion(
                    "gpt-5.6-terra",
                    tool_calls=[
                        ("call_x1", "weather_expert", {"task": "Is Saturday sunny in Lisbon?"}),
                        ("call_m1", "find_museum_hours", {"city": "Lisbon"}),
                    ],
                    prompt_tokens=700,
                    completion_tokens=30,
                ),
                completion(
                    "gpt-5.6-terra",
                    content="Sunny; museum hours unknown.",
                    prompt_tokens=900,
                    completion_tokens=20,
                ),
            ],
            "gpt-5.6-luna": [
                completion("gpt-5.6-luna", content="Sunny, 24 C.", prompt_tokens=80, completion_tokens=6)
            ],
        }
    )
    expert = make_agent(cap, mock, "weather_expert", "gpt-5.6-luna", [])
    planner = make_agent(
        cap,
        mock,
        "planner",
        "gpt-5.6-terra",
        [expert.as_tool(name="weather_expert", description="Ask the weather expert."), find_museum_hours],
    )
    await planner.run("Beach and museums on Saturday?")

    ask = cap.span("execute_tool weather_expert")
    assert ask.attributes[sc.GEN_AI_TRANSFER_MODE] == "return_to_caller"
    assert ask.attributes[sc.GEN_AI_TRANSFER_TARGET_NAME] == "weather_expert"
    assert cap.child_names(ask) == ["invoke_agent weather_expert"]
    # The framework streams the nested agent; its chat span still gets the usage from the final response.
    nested = cap.span("chat gpt-5.6-luna").attributes
    assert nested[sc.GEN_AI_USAGE_INPUT_TOKENS] == 80
    assert nested[sc.GEN_AI_USAGE_OUTPUT_TOKENS] == 6
    assert cap.span("invoke_agent weather_expert").attributes[sc.INFERENCE_COUNT] == 1
    failed = cap.span("execute_tool find_museum_hours")
    assert failed.status.status_code == StatusCode.ERROR
    assert failed.attributes[sc.ERROR_TYPE] == "RuntimeError"
    assert cap.span("invoke_agent planner").status.status_code == StatusCode.UNSET
    assert cap.findings() == []
