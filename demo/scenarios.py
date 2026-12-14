"""The "weekend trip" workflow on each SDK, with scripted model providers. Fully offline.

A user asks for a plan for a sunny Saturday. A triage agent passes the request to a planner, the planner
checks the forecast and the events, may ask a helper agent, and answers. Each SDK runs the variant that its
own design supports (handoff, sub-agent, agent as a tool), so the traces differ only where the SDKs do.

No `from __future__ import annotations` here: LangChain reads the tool annotations at definition time, and
the LangGraph types are imported inside the scenario function.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Any

from agent_otel import GenAITelemetry

PROMPT = "Plan a sunny Saturday in Lisbon"


def forecast(city: str, day: str) -> str:
    """Forecast for a city on a day."""
    return f"{day} in {city}: sunny, 24 C, light wind"


def events(city: str) -> str:
    """Open-air events in a city this weekend."""
    return "Street market on Saturday morning; river concert at 21:00"


@dataclass(frozen=True)
class Scenario:
    key: str
    sdk: str
    package: str
    hook: str
    run: Callable[[GenAITelemetry], Awaitable[Any]]


async def openai_agents(tel: GenAITelemetry) -> Any:
    from agents import Agent, RunConfig, Runner, function_tool
    from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

    from agent_otel.integrations.openai_agents import instrument_openai_agents
    from agent_otel.testing.openai_mock import MockChatCompletions, completion

    instrument_openai_agents(tel)
    mock = MockChatCompletions(
        {
            "gpt-6-luna": [
                completion(
                    "gpt-6-luna",
                    tool_calls=[("call_h1", "transfer_to_planner", {})],
                    prompt_tokens=820,
                    completion_tokens=12,
                ),
                completion(
                    "gpt-6-luna",
                    content="Locals take the 28 tram early, before the crowds.",
                    prompt_tokens=240,
                    completion_tokens=22,
                ),
            ],
            "gpt-6.2-sol": [
                completion(
                    "gpt-6.2-sol",
                    tool_calls=[
                        ("call_w1", "get_weather", {"city": "Lisbon", "day": "Saturday"}),
                        ("call_e1", "list_events", {"city": "Lisbon"}),
                        ("call_g1", "ask_local_guide", {"input": "Best way to reach the market?"}),
                    ],
                    prompt_tokens=1450,
                    completion_tokens=74,
                    cached_tokens=1024,
                ),
                completion(
                    "gpt-6.2-sol",
                    content="Sunny Saturday: tram 28 to the market, river concert at 21:00.",
                    prompt_tokens=1690,
                    completion_tokens=180,
                    cached_tokens=1408,
                    reasoning_tokens=64,
                ),
            ],
        }
    )

    def model(name: str) -> Any:
        return OpenAIChatCompletionsModel(model=name, openai_client=mock.async_client())

    guide = Agent(name="Local guide", instructions="Give one local tip.", model=model("gpt-6-luna"))
    planner = Agent(
        name="Planner",
        instructions="Plan the day.",
        model=model("gpt-6.2-sol"),
        tools=[
            function_tool(forecast, name_override="get_weather"),
            function_tool(events, name_override="list_events"),
            guide.as_tool(tool_name="ask_local_guide", tool_description="Ask the local guide."),
        ],
    )
    triage = Agent(
        name="Triage", instructions="Route the request.", model=model("gpt-6-luna"), handoffs=[planner]
    )
    return await Runner.run(
        triage, PROMPT, run_config=RunConfig(workflow_name="Weekend trip", group_id="trip-001")
    )


async def langgraph(tel: GenAITelemetry) -> Any:
    from langchain_core.messages import HumanMessage
    from langchain_core.tools import InjectedToolCallId, tool
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import InjectedState, ToolNode, tools_condition
    from langgraph.types import Command

    from agent_otel.integrations.langgraph import AgentOtelCallbackHandler
    from agent_otel.testing.langchain_mock import ScriptedChatModel, ai_message

    @tool("transfer_to_planner")
    def transfer_to_planner(
        state: Annotated[MessagesState, InjectedState], tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> Command:
        """Hand the conversation to the planner agent."""
        note = {
            "role": "tool",
            "content": "Transferred",
            "name": "transfer_to_planner",
            "tool_call_id": tool_call_id,
        }
        return Command(goto="planner", graph=Command.PARENT, update={"messages": [*state["messages"], note]})

    def agent(name: str, model: ScriptedChatModel, tools: list[Any]) -> Any:
        def call_model(state: MessagesState) -> dict[str, Any]:
            return {"messages": [model.bind_tools(tools).invoke(state["messages"])]}

        graph = StateGraph(MessagesState)
        graph.add_node("model", call_model)
        graph.add_node("tools", ToolNode(tools))
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", tools_condition)
        graph.add_edge("tools", "model")
        return graph.compile(name=name)

    triage = ScriptedChatModel(
        model_name="claude-haiku-5-5",
        provider="anthropic",
        responses=[
            ai_message(
                "claude-haiku-5-5",
                tool_calls=[("toolu_h1", "transfer_to_planner", {})],
                input_tokens=780,
                output_tokens=14,
                finish_reason="tool_use",
            )
        ],
    )
    planner = ScriptedChatModel(
        model_name="gpt-6.1-terra",
        provider="openai",
        responses=[
            ai_message(
                "gpt-6.1-terra",
                tool_calls=[
                    ("call_w1", "get_weather", {"city": "Lisbon", "day": "Saturday"}),
                    ("call_e1", "list_events", {"city": "Lisbon"}),
                ],
                input_tokens=1400,
                output_tokens=58,
                cache_read=1024,
            ),
            ai_message(
                "gpt-6.1-terra",
                content="Sunny Saturday: market in the morning, concert at 21:00.",
                input_tokens=1610,
                output_tokens=150,
                cache_read=1280,
            ),
        ],
    )
    root = StateGraph(MessagesState)
    root.add_node("triage", agent("triage", triage, [transfer_to_planner]), destinations=("planner",))
    root.add_node(
        "planner",
        agent("planner", planner, [tool("get_weather")(forecast), tool("list_events")(events)]),
    )
    root.add_edge(START, "triage")
    handler = AgentOtelCallbackHandler(tel, agent_nodes={"triage", "planner"})
    graph = root.compile(name="weekend_trip")
    return await graph.ainvoke(
        {"messages": [HumanMessage(PROMPT)]},
        config={"callbacks": [handler], "configurable": {"thread_id": "trip-001"}},
    )


async def google_adk(tel: GenAITelemetry) -> Any:
    from google.adk.agents import LlmAgent
    from google.adk.runners import InMemoryRunner
    from google.adk.tools.agent_tool import AgentTool
    from google.genai import types

    from agent_otel.integrations.google_adk import AgentOtelPlugin
    from agent_otel.testing.gemini_mock import ScriptedGeminiLlm, gemini_response

    def get_weather(city: str, day: str) -> dict[str, Any]:
        """Forecast for a city on a day."""
        return {"forecast": forecast(city, day)}

    def list_events(city: str) -> dict[str, Any]:
        """Open-air events in a city this weekend."""
        return {"events": events(city)}

    guide = LlmAgent(
        name="local_guide",
        description="Gives one local tip.",
        model=ScriptedGeminiLlm(
            model="gemini-3.6-flash",
            responses=[
                gemini_response(
                    "gemini-3.6-flash", text="Take tram 28 early.", prompt_tokens=210, candidates_tokens=9
                )
            ],
        ),
    )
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
                        ("fc-g1", "local_guide", {"request": "Best way to the market?"}),
                    ],
                    prompt_tokens=1500,
                    candidates_tokens=62,
                    thoughts_tokens=210,
                    cached_tokens=1024,
                ),
                gemini_response(
                    "gemini-4-hydrogen",
                    text="Sunny Saturday: tram 28 to the market, concert at 21:00.",
                    prompt_tokens=1720,
                    candidates_tokens=140,
                    cached_tokens=1280,
                ),
            ],
        ),
        tools=[get_weather, list_events, AgentTool(agent=guide)],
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
                    prompt_tokens=760,
                    candidates_tokens=11,
                )
            ],
        ),
        sub_agents=[planner],
    )
    runner = InMemoryRunner(agent=triage, app_name="weekend_trip", plugins=[AgentOtelPlugin(tel)])
    await runner.session_service.create_session(
        app_name="weekend_trip", user_id="user-1", session_id="trip-001"
    )
    message = types.Content(role="user", parts=[types.Part(text=PROMPT)])
    return [e async for e in runner.run_async(user_id="user-1", session_id="trip-001", new_message=message)]


async def claude_agent_sdk(tel: GenAITelemetry) -> Any:
    from claude_agent_sdk import ClaudeAgentOptions, query

    from agent_otel.integrations.claude_agent_sdk import ClaudeAgentTracer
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

    session, sonnet, haiku = "trip-001", "claude-sonnet-5-5", "claude-haiku-5-5"
    scout = {
        "subagent_type": "event-scout",
        "description": "Find events",
        "prompt": "Events in Lisbon on Saturday?",
    }
    script = [
        system_init(session, sonnet, tools=["get_weather", "Task"]),
        assistant(
            "msg_1",
            sonnet,
            [text("Checking the forecast.")],
            usage={
                "input_tokens": 24,
                "cache_read_input_tokens": 1800,
                "cache_creation_input_tokens": 300,
                "output_tokens": 85,
            },
            session_id=session,
        ),
        assistant(
            "msg_1",
            sonnet,
            [tool_use("toolu_1", "get_weather", {"city": "Lisbon", "day": "Saturday"})],
            usage={
                "input_tokens": 24,
                "cache_read_input_tokens": 1800,
                "cache_creation_input_tokens": 300,
                "output_tokens": 85,
            },
            stop_reason="tool_use",
            session_id=session,
        ),
        hook("PreToolUse", "toolu_1", "get_weather", session_id=session),
        hook("PostToolUse", "toolu_1", "get_weather", tool_response="sunny", session_id=session),
        tool_result("toolu_1", forecast("Lisbon", "Saturday"), session_id=session),
        assistant(
            "msg_2",
            sonnet,
            [tool_use("toolu_2", "Task", scout)],
            usage={"input_tokens": 40, "cache_read_input_tokens": 2150, "output_tokens": 60},
            stop_reason="tool_use",
            session_id=session,
        ),
        hook("PreToolUse", "toolu_2", "Task", scout, session_id=session),
        assistant(
            "msg_3",
            haiku,
            [tool_use("toolu_3", "list_events", {"city": "Lisbon"})],
            usage={"input_tokens": 900, "output_tokens": 30},
            stop_reason="tool_use",
            session_id=session,
            parent_tool_use_id="toolu_2",
        ),
        tool_result("toolu_3", events("Lisbon"), session_id=session, parent_tool_use_id="toolu_2"),
        assistant(
            "msg_4",
            haiku,
            [text("Market in the morning, concert at 21:00.")],
            usage={"input_tokens": 990, "output_tokens": 25},
            stop_reason="end_turn",
            session_id=session,
            parent_tool_use_id="toolu_2",
        ),
        hook("PostToolUse", "toolu_2", "Task", scout, tool_response="two events", session_id=session),
        tool_result("toolu_2", "Market in the morning, concert at 21:00.", session_id=session),
        assistant(
            "msg_5",
            sonnet,
            [text("Sunny Saturday: market in the morning, concert at 21:00.")],
            usage={"input_tokens": 120, "cache_read_input_tokens": 2300, "output_tokens": 150},
            stop_reason="end_turn",
            session_id=session,
        ),
        result(
            session,
            usage={"input_tokens": 2074, "output_tokens": 350},
            total_cost_usd=0.0071,
            num_turns=3,
            text_result="Sunny Saturday: market in the morning, concert at 21:00.",
        ),
    ]
    tracer = ClaudeAgentTracer(tel, agent_name="trip-planner")
    options = tracer.with_hooks(ClaudeAgentOptions(model=sonnet))
    stream = query(prompt=PROMPT, options=options, transport=FakeClaudeCLI(script))
    return [message async for message in tracer.trace(stream)]


async def agent_framework(tel: GenAITelemetry) -> Any:
    from agent_framework import Agent
    from agent_framework.openai import OpenAIChatCompletionClient

    from agent_otel.integrations.agent_framework import agent_otel_middleware
    from agent_otel.testing.openai_mock import MockChatCompletions, completion

    mock = MockChatCompletions(
        {
            "gpt-5.6-terra": [
                completion(
                    "gpt-5.6-terra",
                    tool_calls=[
                        ("call_w1", "forecast", {"city": "Lisbon", "day": "Saturday"}),
                        ("call_e1", "events", {"city": "Lisbon"}),
                        ("call_g1", "local_guide", {"task": "Best way to the market?"}),
                    ],
                    prompt_tokens=1380,
                    completion_tokens=70,
                    cached_tokens=1024,
                ),
                completion(
                    "gpt-5.6-terra",
                    content="Sunny Saturday: tram 28 to the market, concert at 21:00.",
                    prompt_tokens=1600,
                    completion_tokens=160,
                    cached_tokens=1280,
                ),
            ],
            "gpt-5.6-luna": [
                completion(
                    "gpt-5.6-luna", content="Take tram 28 early.", prompt_tokens=220, completion_tokens=10
                )
            ],
        }
    )

    def make(name: str, model: str, tools: list[Any]) -> Any:
        client = OpenAIChatCompletionClient(model=model, async_client=mock.async_client())
        return Agent(
            client=client,
            name=name,
            instructions=f"You are the {name}.",
            tools=tools,
            middleware=agent_otel_middleware(tel),
        )

    guide = make("local_guide", "gpt-5.6-luna", [])
    planner = make(
        "planner",
        "gpt-5.6-terra",
        [forecast, events, guide.as_tool(name="local_guide", description="Ask the local guide.")],
    )
    return await planner.run(PROMPT, session=planner.create_session(session_id="trip-001"))


SCENARIOS = (
    Scenario("openai-agents", "OpenAI Agents SDK", "openai-agents", "TracingProcessor", openai_agents),
    Scenario("langgraph", "LangGraph", "langgraph", "callback handler", langgraph),
    Scenario("google-adk", "Google ADK", "google-adk", "Runner plugin", google_adk),
    Scenario("claude-agent-sdk", "Claude Agent SDK", "claude-agent-sdk", "stream + hooks", claude_agent_sdk),
    Scenario(
        "agent-framework", "Microsoft Agent Framework", "agent-framework-core", "middleware", agent_framework
    ),
)
