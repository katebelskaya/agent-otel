"""A9: the OpenAI Agents SDK, run offline against a scripted Chat Completions endpoint."""

from __future__ import annotations

import pytest

pytest.importorskip("agents")

from agents import Agent, RunConfig, Runner, function_tool
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from opentelemetry.trace import SpanKind, StatusCode

from agent_otel import semconv as sc
from agent_otel.integrations.openai_agents import instrument_openai_agents
from agent_otel.testing import capture
from agent_otel.testing.openai_mock import MockChatCompletions, completion


@function_tool
def get_weather(city: str, day: str) -> str:
    """Forecast for a city on a day."""
    return f"{day} in {city}: sunny, 24 C"


@function_tool
def list_events(city: str) -> str:
    """Open-air events in a city this weekend."""
    return "Evening concert by the river; street market on Saturday morning"


@function_tool
def find_museum_hours(city: str) -> str:
    """Opening hours of the main museums."""
    raise RuntimeError("upstream timeout")


def model(name: str, mock: MockChatCompletions) -> OpenAIChatCompletionsModel:
    return OpenAIChatCompletionsModel(model=name, openai_client=mock.async_client())


@pytest.fixture
def cap():
    capture_ = capture()
    instrument_openai_agents(capture_.telemetry)
    return capture_


async def test_handoff_then_tools(cap):
    mock = MockChatCompletions(
        {
            "gpt-6-luna": [
                completion(
                    "gpt-6-luna",
                    tool_calls=[("call_h1", "transfer_to_planner", {})],
                    prompt_tokens=820,
                    completion_tokens=12,
                ),
            ],
            "gpt-6.2-sol": [
                completion(
                    "gpt-6.2-sol",
                    tool_calls=[
                        ("call_w1", "get_weather", {"city": "Lisbon", "day": "Saturday"}),
                        ("call_e1", "list_events", {"city": "Lisbon"}),
                    ],
                    prompt_tokens=1450,
                    completion_tokens=60,
                    cached_tokens=1024,
                ),
                completion(
                    "gpt-6.2-sol",
                    content="Saturday looks sunny: market in the morning, concert by the river at night.",
                    prompt_tokens=1620,
                    completion_tokens=180,
                    cached_tokens=1408,
                    reasoning_tokens=64,
                ),
            ],
        }
    )
    planner = Agent(
        name="Planner",
        instructions="Plan the day.",
        model=model("gpt-6.2-sol", mock),
        tools=[get_weather, list_events],
    )
    triage = Agent(
        name="Triage", instructions="Route the request.", model=model("gpt-6-luna", mock), handoffs=[planner]
    )

    result = await Runner.run(
        triage,
        "Plan a sunny Saturday in Lisbon",
        run_config=RunConfig(workflow_name="Trip helper", group_id="conv-42"),
    )
    assert "sunny" in result.final_output
    assert mock.remaining() == 0

    root = cap.span("invoke_runner Trip helper")
    assert root.parent is None
    assert root.attributes[sc.GEN_AI_CONVERSATION_ID] == "conv-42"
    assert cap.child_names(root) == ["invoke_agent Triage", "invoke_agent Planner"]

    triage_span = cap.span("invoke_agent Triage")
    assert cap.child_names(triage_span) == ["chat gpt-6-luna", "execute_tool transfer_to_planner"]
    handoff = cap.span("execute_tool transfer_to_planner").attributes
    assert handoff[sc.GEN_AI_TRANSFER_MODE] == "pass_control"
    assert handoff[sc.GEN_AI_TRANSFER_TARGET_NAME] == "Planner"
    assert handoff[sc.GEN_AI_TOOL_NAME] == "transfer_to_planner"

    planner_span = cap.span("invoke_agent Planner")
    names = cap.child_names(planner_span)
    assert names[0] == names[-1] == "chat gpt-6.2-sol"
    assert sorted(names[1:-1]) == ["execute_tool get_weather", "execute_tool list_events"]

    weather = cap.span("execute_tool get_weather").attributes
    assert weather[sc.GEN_AI_TOOL_CALL_ID] == "call_w1"
    assert weather[sc.GEN_AI_AGENT_NAME] == "Planner"
    assert weather[sc.GEN_AI_TOOL_TYPE] == "function"

    luna = cap.span("chat gpt-6-luna")
    assert luna.kind == SpanKind.CLIENT
    assert luna.attributes[sc.GEN_AI_PROVIDER_NAME] == "openai"
    assert luna.attributes[sc.SERVER_ADDRESS] == "mock-openai.invalid"
    assert luna.attributes[sc.GEN_AI_USAGE_INPUT_TOKENS] == 820
    assert luna.attributes[sc.COST_TOTAL_USD] == pytest.approx(0.000088)  # 820*0.10 + 12*0.50, per 1M

    final = cap.spans_named("chat gpt-6.2-sol")[-1].attributes
    assert final[sc.GEN_AI_USAGE_INPUT_TOKENS] == 1620
    assert final[sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 1408
    assert final[sc.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 64

    runner = root.attributes
    assert runner[sc.GEN_AI_USAGE_INPUT_TOKENS] == 820 + 1450 + 1620
    assert runner[sc.INFERENCE_COUNT] == 3
    assert runner[sc.TOOL_COUNT] == 3
    assert runner[sc.COST_TOTAL_USD] == pytest.approx(0.000088 + 0.0015544 + 0.0023648)
    assert cap.findings() == []


async def test_agent_as_tool_is_a_return_to_caller_transfer(cap):
    mock = MockChatCompletions(
        {
            "gpt-6.2-sol": [
                completion(
                    "gpt-6.2-sol",
                    tool_calls=[("call_x1", "ask_weather_expert", {"input": "Is Saturday sunny in Lisbon?"})],
                    prompt_tokens=500,
                    completion_tokens=20,
                ),
                completion(
                    "gpt-6.2-sol", content="Yes, plan the beach.", prompt_tokens=700, completion_tokens=30
                ),
            ],
            "gpt-6-luna": [
                completion("gpt-6-luna", content="Sunny, 24 C.", prompt_tokens=90, completion_tokens=8)
            ],
        }
    )
    expert = Agent(
        name="Weather expert", instructions="Answer weather questions.", model=model("gpt-6-luna", mock)
    )
    planner = Agent(
        name="Planner",
        instructions="Plan the day.",
        model=model("gpt-6.2-sol", mock),
        tools=[expert.as_tool(tool_name="ask_weather_expert", tool_description="Ask the weather expert.")],
    )
    await Runner.run(planner, "Beach on Saturday?", run_config=RunConfig(workflow_name="Beach check"))

    ask = cap.span("execute_tool ask_weather_expert")
    assert ask.attributes[sc.GEN_AI_TRANSFER_MODE] == "return_to_caller"
    assert ask.attributes[sc.GEN_AI_TRANSFER_TARGET_NAME] == "Weather expert"
    assert cap.child_names(ask) == ["invoke_agent Weather expert"]
    assert cap.child_names(cap.span("invoke_agent Weather expert")) == ["chat gpt-6-luna"]
    assert cap.span("invoke_agent Planner").attributes[sc.INFERENCE_COUNT] == 3
    assert cap.findings() == []


async def test_tool_error_is_recorded_and_the_run_goes_on(cap):
    mock = MockChatCompletions(
        [
            completion(
                "gpt-6.2-sol",
                tool_calls=[("call_m1", "find_museum_hours", {"city": "Lisbon"})],
                prompt_tokens=300,
                completion_tokens=15,
            ),
            completion(
                "gpt-6.2-sol",
                content="Museum hours are not available right now.",
                prompt_tokens=360,
                completion_tokens=12,
            ),
        ]
    )
    planner = Agent(name="Planner", model=model("gpt-6.2-sol", mock), tools=[find_museum_hours])
    result = await Runner.run(planner, "When do museums open?")
    assert "not available" in result.final_output

    failed = cap.span("execute_tool find_museum_hours")
    assert failed.status.status_code == StatusCode.ERROR
    assert failed.attributes[sc.ERROR_TYPE]
    assert cap.span("invoke_runner Agent workflow").status.status_code == StatusCode.UNSET
    assert cap.findings() == []
