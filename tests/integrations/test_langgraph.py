"""A10: LangGraph, two agent sub-graphs and a transfer tool, run offline with scripted chat models."""

from __future__ import annotations

from typing import Annotated

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import HumanMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition
from langgraph.types import Command
from opentelemetry.trace import StatusCode

from agent_otel import semconv as sc
from agent_otel.integrations.langgraph import AgentOtelCallbackHandler
from agent_otel.testing import capture
from agent_otel.testing.langchain_mock import ScriptedChatModel, ai_message


@tool
def get_weather(city: str, day: str) -> str:
    """Forecast for a city on a day."""
    return f"{day} in {city}: sunny, 24 C"


@tool
def list_events(city: str) -> str:
    """Open-air events in a city this weekend."""
    return "Evening concert by the river; street market on Saturday morning"


@tool
def find_museum_hours(city: str) -> str:
    """Opening hours of the main museums."""
    raise RuntimeError("upstream timeout")


@tool("transfer_to_planner")
def transfer_to_planner(
    state: Annotated[MessagesState, InjectedState], tool_call_id: Annotated[str, InjectedToolCallId]
) -> Command:
    """Hand the conversation to the planner agent."""
    message = {
        "role": "tool",
        "content": "Transferred to planner",
        "name": "transfer_to_planner",
        "tool_call_id": tool_call_id,
    }
    return Command(goto="planner", graph=Command.PARENT, update={"messages": [*state["messages"], message]})


def agent(name: str, model: ScriptedChatModel, tools: list, *, handle_tool_errors: bool = False) -> object:
    def call_model(state: MessagesState) -> dict:
        return {"messages": [model.bind_tools(tools).invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=handle_tool_errors))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(name=name)


def trip_graph() -> object:
    triage_model = ScriptedChatModel(
        model_name="claude-haiku-5-5",
        provider="anthropic",
        responses=[
            ai_message(
                "claude-haiku-5-5",
                tool_calls=[("toolu_h1", "transfer_to_planner", {})],
                input_tokens=410,
                output_tokens=9,
                finish_reason="tool_use",
            ),
        ],
    )
    planner_model = ScriptedChatModel(
        model_name="gpt-6.1-terra",
        provider="openai",
        responses=[
            ai_message(
                "gpt-6.1-terra",
                tool_calls=[
                    ("call_w1", "get_weather", {"city": "Lisbon", "day": "Saturday"}),
                    ("call_e1", "list_events", {"city": "Lisbon"}),
                ],
                input_tokens=900,
                output_tokens=40,
                cache_read=512,
            ),
            ai_message(
                "gpt-6.1-terra",
                content="Sunny Saturday: market, then the river concert.",
                input_tokens=1100,
                output_tokens=120,
            ),
        ],
    )
    root = StateGraph(MessagesState)
    root.add_node("triage", agent("triage", triage_model, [transfer_to_planner]), destinations=("planner",))
    root.add_node("planner", agent("planner", planner_model, [get_weather, list_events]))
    root.add_edge(START, "triage")
    return root.compile(name="trip_helper")


async def test_two_agents_and_a_transfer():
    cap = capture()
    handler = AgentOtelCallbackHandler(cap.telemetry, agent_nodes={"triage", "planner"})
    result = await trip_graph().ainvoke(
        {"messages": [HumanMessage("Plan a sunny Saturday in Lisbon")]},
        config={"callbacks": [handler], "configurable": {"thread_id": "thread-7"}},
    )
    assert "Sunny Saturday" in result["messages"][-1].content

    root = cap.span("invoke_workflow trip_helper")
    assert root.parent is None
    assert root.attributes[sc.GEN_AI_CONVERSATION_ID] == "thread-7"
    assert cap.child_names(root) == ["invoke_agent triage", "invoke_agent planner"]

    triage = cap.span("invoke_agent triage")
    assert triage.status.status_code == StatusCode.UNSET  # the handoff bubbles up, it is not an error
    assert cap.child_names(triage) == ["chat claude-haiku-5-5", "execute_tool transfer_to_planner"]
    transfer = cap.span("execute_tool transfer_to_planner").attributes
    assert transfer[sc.GEN_AI_TRANSFER_MODE] == "pass_control"
    assert transfer[sc.GEN_AI_TRANSFER_TARGET_NAME] == "planner"
    assert transfer[sc.GEN_AI_TOOL_CALL_ID] == "toolu_h1"
    assert transfer[sc.GEN_AI_AGENT_NAME] == "triage"

    haiku = cap.span("chat claude-haiku-5-5").attributes
    assert haiku[sc.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert haiku[sc.GEN_AI_RESPONSE_FINISH_REASONS] == ("tool_use",)
    assert haiku[sc.COST_TOTAL_USD] == pytest.approx(0.0000455)  # 410*0.10 + 9*0.50, per 1M

    planner = cap.span("invoke_agent planner")
    names = cap.child_names(planner)
    assert names[0] == names[-1] == "chat gpt-6.1-terra"
    assert sorted(names[1:-1]) == ["execute_tool get_weather", "execute_tool list_events"]
    terra = cap.spans_named("chat gpt-6.1-terra")[0].attributes
    assert terra[sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 512
    assert terra[sc.GEN_AI_RESPONSE_MODEL] == "gpt-6.1-terra"

    assert root.attributes[sc.GEN_AI_USAGE_INPUT_TOKENS] == 410 + 900 + 1100
    assert root.attributes[sc.INFERENCE_COUNT] == 3
    assert root.attributes[sc.TOOL_COUNT] == 3
    assert cap.findings() == []


async def test_tool_error_inside_a_tool_node():
    cap = capture()
    model = ScriptedChatModel(
        model_name="gpt-6.1-terra",
        responses=[
            ai_message(
                "gpt-6.1-terra",
                tool_calls=[("call_m1", "find_museum_hours", {"city": "Lisbon"})],
                input_tokens=300,
                output_tokens=15,
            ),
            ai_message(
                "gpt-6.1-terra", content="Museum hours are not available.", input_tokens=350, output_tokens=10
            ),
        ],
    )
    graph = agent("museum_helper", model, [find_museum_hours], handle_tool_errors=True)
    handler = AgentOtelCallbackHandler(cap.telemetry)
    result = await graph.ainvoke(
        {"messages": [HumanMessage("Museum hours?")]}, config={"callbacks": [handler]}
    )
    assert result["messages"][-1].content == "Museum hours are not available."

    failed = cap.span("execute_tool find_museum_hours")
    assert failed.status.status_code == StatusCode.ERROR
    assert failed.attributes[sc.ERROR_TYPE] == "RuntimeError"
    workflow = cap.span("invoke_workflow museum_helper")
    assert workflow.status.status_code == StatusCode.UNSET
    assert cap.child_names(workflow)[0] == "chat gpt-6.1-terra"
    assert cap.findings() == []
