"""A5: invocation spans carry the usage, cost and call counts of their subtree."""

from __future__ import annotations

import pytest

from agent_otel import Usage
from agent_otel import semconv as sc
from agent_otel.testing import capture


def run_nested_workflow(tel):
    """runner -> triage -> [chat, tool(expert as tool) -> expert -> chat, chat inside a plain tool]."""
    runner = tel.start_invocation(sc.Operation.INVOKE_RUNNER, "Trip workflow")
    triage = tel.start_invocation(sc.Operation.INVOKE_AGENT, "triage", parent=runner)
    chat = tel.start_inference("gpt-4o-mini", "openai", parent=triage)
    tel.end_inference(chat, usage=Usage(input_tokens=1000, output_tokens=100))
    ask = tel.start_tool(
        "ask_expert",
        parent=triage,
        transfer_mode=sc.TransferMode.RETURN_TO_CALLER,
        transfer_target="expert",
    )
    expert = tel.start_invocation(sc.Operation.INVOKE_AGENT, "expert", parent=ask)
    inner = tel.start_inference("gpt-4.1", "openai", parent=expert)
    tel.end_inference(inner, usage=Usage(input_tokens=2000, output_tokens=500, cache_read_input_tokens=1000))
    tel.end_invocation(expert)
    tel.end_tool(ask)
    summarize = tel.start_tool("summarize_page", parent=triage)
    quarantined = tel.start_inference("gpt-4o-mini", "openai", parent=summarize)
    tel.end_inference(quarantined, usage=Usage(input_tokens=500, output_tokens=50))
    tel.end_tool(summarize)
    tel.end_invocation(triage)
    tel.end_invocation(runner)


def test_subtree_totals_on_invocations():
    cap = capture()
    run_nested_workflow(cap.telemetry)

    expert = cap.span("invoke_agent expert").attributes
    assert expert[sc.GEN_AI_USAGE_INPUT_TOKENS] == 2000
    assert expert[sc.GEN_AI_USAGE_OUTPUT_TOKENS] == 500
    assert expert[sc.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 1000
    assert expert[sc.INFERENCE_COUNT] == 1
    assert expert[sc.TOOL_COUNT] == 0

    triage = cap.span("invoke_agent triage").attributes
    assert triage[sc.GEN_AI_USAGE_INPUT_TOKENS] == 3500
    assert triage[sc.GEN_AI_USAGE_OUTPUT_TOKENS] == 650
    assert triage[sc.INFERENCE_COUNT] == 3
    assert triage[sc.TOOL_COUNT] == 2

    runner = cap.span("invoke_runner Trip workflow").attributes
    assert runner[sc.GEN_AI_USAGE_INPUT_TOKENS] == 3500
    assert runner[sc.INFERENCE_COUNT] == 3


def test_cost_rolls_up_without_double_counting():
    cap = capture()
    run_nested_workflow(cap.telemetry)
    chats = [s for s in cap.spans if s.attributes.get(sc.GEN_AI_OPERATION_NAME) in sc.INFERENCE_OPERATIONS]
    assert len(chats) == 3
    per_call = sum(s.attributes[sc.COST_TOTAL_USD] for s in chats)
    runner = cap.span("invoke_runner Trip workflow").attributes
    assert runner[sc.COST_TOTAL_USD] == pytest.approx(per_call)
    expert_cost = cap.span("invoke_agent expert").attributes[sc.COST_TOTAL_USD]
    # gpt-4.1: 1000 uncached * 2.00 + 1000 cached * 0.50 + 500 out * 8.00, per 1M
    assert expert_cost == pytest.approx(0.0065)


def test_tool_spans_do_not_get_usage_attributes():
    cap = capture()
    run_nested_workflow(cap.telemetry)
    for name in ("execute_tool ask_expert", "execute_tool summarize_page"):
        attrs = cap.span(name).attributes
        assert sc.GEN_AI_USAGE_INPUT_TOKENS not in attrs
        assert sc.COST_TOTAL_USD not in attrs


def test_invocation_without_model_calls_gets_counts_only():
    cap = capture()
    tel = cap.telemetry
    agent = tel.start_invocation(sc.Operation.INVOKE_AGENT, "toolsmith")
    tel.end_tool(tel.start_tool("noop", parent=agent))
    tel.end_invocation(agent)
    attrs = cap.span("invoke_agent toolsmith").attributes
    assert attrs[sc.TOOL_COUNT] == 1
    assert attrs[sc.INFERENCE_COUNT] == 0
    assert sc.GEN_AI_USAGE_INPUT_TOKENS not in attrs
    assert sc.COST_TOTAL_USD not in attrs


def test_conformance_holds_for_rolled_up_spans():
    cap = capture()
    run_nested_workflow(cap.telemetry)
    assert cap.findings() == []
