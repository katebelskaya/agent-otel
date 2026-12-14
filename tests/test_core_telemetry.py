"""A4: the core API emits spans that follow the pinned conventions."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from opentelemetry.trace import SpanKind, StatusCode

from agent_otel import GenAITelemetry, Usage
from agent_otel import semconv as sc
from agent_otel.testing import capture


def ns(year: int, month: int, day: int) -> int:
    return int(datetime(year, month, day, 12, tzinfo=UTC).timestamp() * 1e9)


def test_invocation_spans_have_conventional_names_and_kinds():
    cap = capture()
    tel = cap.telemetry
    runner = tel.start_invocation(sc.Operation.INVOKE_RUNNER, "Trip workflow")
    agent = tel.start_invocation(
        sc.Operation.INVOKE_AGENT, "planner", parent=runner, description="Plans trips"
    )
    flow = tel.start_invocation(sc.Operation.INVOKE_WORKFLOW, "support_graph", parent=None)
    remote = tel.start_invocation(
        sc.Operation.INVOKE_AGENT, "claude-code", kind=SpanKind.CLIENT, provider="anthropic", parent=None
    )
    for span in (agent, runner, flow, remote):
        tel.end_invocation(span)

    a = cap.span("invoke_agent planner")
    assert a.kind == SpanKind.INTERNAL
    assert a.attributes[sc.GEN_AI_OPERATION_NAME] == "invoke_agent"
    assert a.attributes[sc.GEN_AI_AGENT_NAME] == "planner"
    assert a.attributes[sc.GEN_AI_AGENT_DESCRIPTION] == "Plans trips"
    assert cap.parent(a).name == "invoke_runner Trip workflow"
    assert cap.span("invoke_workflow support_graph").parent is None
    r = cap.span("invoke_agent claude-code")
    assert r.kind == SpanKind.CLIENT
    assert r.attributes[sc.GEN_AI_PROVIDER_NAME] == "anthropic"
    assert a.instrumentation_scope.name == "agent_otel"
    assert a.instrumentation_scope.schema_url == sc.SCHEMA_URL


def test_inference_span_records_request_response_usage_and_cost():
    cap = capture()
    tel = cap.telemetry
    span = tel.start_inference(
        "gpt-4o-mini", "openai", request_params={"temperature": 0.2, "max_tokens": 256, "stream": False}
    )
    cost = tel.end_inference(
        span,
        usage=Usage(input_tokens=1000, output_tokens=200),
        response_model="gpt-4o-mini-2024-07-18",
        response_id="chatcmpl-1",
        finish_reasons=["stop"],
    )
    s = cap.span("chat gpt-4o-mini")
    assert s.kind == SpanKind.CLIENT
    attrs = s.attributes
    assert attrs[sc.GEN_AI_OPERATION_NAME] == "chat"
    assert attrs[sc.GEN_AI_PROVIDER_NAME] == "openai"
    assert attrs[sc.GEN_AI_REQUEST_MODEL] == "gpt-4o-mini"
    assert attrs[sc.GEN_AI_REQUEST_TEMPERATURE] == 0.2
    assert attrs[sc.GEN_AI_REQUEST_MAX_TOKENS] == 256
    assert attrs[sc.GEN_AI_REQUEST_STREAM] is False
    assert attrs[sc.GEN_AI_RESPONSE_MODEL] == "gpt-4o-mini-2024-07-18"
    assert attrs[sc.GEN_AI_RESPONSE_ID] == "chatcmpl-1"
    assert tuple(attrs[sc.GEN_AI_RESPONSE_FINISH_REASONS]) == ("stop",)
    assert attrs[sc.GEN_AI_USAGE_INPUT_TOKENS] == 1000
    assert attrs[sc.GEN_AI_USAGE_OUTPUT_TOKENS] == 200
    assert attrs[sc.PRICING_STATUS] == "priced"
    assert attrs[sc.PRICING_KEY] == "gpt-4o-mini"
    assert attrs[sc.COST_TOTAL_USD] == pytest.approx(0.00027)  # 1000*0.15 + 200*0.60, per 1M
    assert cost is not None
    assert float(cost.total_usd) == pytest.approx(0.00027)


def test_generate_content_operation_and_unknown_model():
    cap = capture()
    tel = cap.telemetry
    span = tel.start_inference("in-house-model", "gcp.vertex_ai", operation=sc.Operation.GENERATE_CONTENT)
    tel.end_inference(span, usage=Usage(input_tokens=5, output_tokens=5))
    s = cap.span("generate_content in-house-model")
    assert s.attributes[sc.PRICING_STATUS] == "unknown_model"
    assert sc.COST_TOTAL_USD not in s.attributes


def test_inference_without_usage_or_model():
    cap = capture()
    tel = cap.telemetry
    tel.end_inference(tel.start_inference(None, "openai"))
    s = cap.span("chat")
    assert sc.GEN_AI_REQUEST_MODEL not in s.attributes
    assert s.attributes[sc.PRICING_STATUS] == "no_usage"


def test_tool_span_and_transfer_refinement():
    cap = capture()
    tel = cap.telemetry
    agent = tel.start_invocation(sc.Operation.INVOKE_AGENT, "triage")
    tool = tel.start_tool(
        "get_weather", call_id="call_1", agent_name="triage", description="Forecast", parent=agent
    )
    tel.end_tool(tool, result={"temp_c": 21})
    transfer = tel.start_tool(
        "transfer_to_planner",
        call_id="call_2",
        parent=agent,
        transfer_mode=sc.TransferMode.PASS_CONTROL,
        transfer_target="planner",
    )
    tel.end_tool(transfer)
    late = tel.start_tool("ask_expert", parent=agent)
    tel.mark_transfer(late, sc.TransferMode.RETURN_TO_CALLER, "expert")
    tel.end_tool(late)
    tel.end_invocation(agent)

    t = cap.span("execute_tool get_weather")
    assert t.kind == SpanKind.INTERNAL
    assert t.attributes[sc.GEN_AI_OPERATION_NAME] == "execute_tool"
    assert t.attributes[sc.GEN_AI_TOOL_NAME] == "get_weather"
    assert t.attributes[sc.GEN_AI_TOOL_CALL_ID] == "call_1"
    assert t.attributes[sc.GEN_AI_TOOL_TYPE] == "function"
    assert t.attributes[sc.GEN_AI_AGENT_NAME] == "triage"
    assert sc.GEN_AI_TOOL_CALL_RESULT not in t.attributes  # content capture is off
    h = cap.span("execute_tool transfer_to_planner")
    assert h.attributes[sc.GEN_AI_TRANSFER_MODE] == "pass_control"
    assert h.attributes[sc.GEN_AI_TRANSFER_TARGET_NAME] == "planner"
    e = cap.span("execute_tool ask_expert")
    assert e.attributes[sc.GEN_AI_TRANSFER_MODE] == "return_to_caller"
    assert cap.findings() == []


def test_errors_set_status_type_and_event():
    cap = capture()
    tel = cap.telemetry
    tool = tel.start_tool("lookup")
    tel.end_tool(tool, error=ValueError("bad city"))
    data_error = tel.start_tool("search")
    tel.end_tool(data_error, error="tool_error")
    t = cap.span("execute_tool lookup")
    assert t.status.status_code == StatusCode.ERROR
    assert t.attributes[sc.ERROR_TYPE] == "ValueError"
    assert any(event.name == "exception" for event in t.events)
    d = cap.span("execute_tool search")
    assert d.status.status_code == StatusCode.ERROR
    assert d.attributes[sc.ERROR_TYPE] == "tool_error"


def test_context_manager_api_nests_and_records_errors():
    cap = capture()
    tel = cap.telemetry
    with tel.invocation(sc.Operation.INVOKE_AGENT, "solo") as agent:
        with tel.inference("gpt-4.1-mini", "openai") as call:
            call.record(usage=Usage(input_tokens=10, output_tokens=5), finish_reasons=["tool_calls"])
        with tel.tool("add", call_id="c1", arguments={"a": 1, "b": 2}) as tool:
            tool.set_result(3)
        assert agent.span.is_recording()
    with pytest.raises(RuntimeError), tel.tool("explode"):
        raise RuntimeError("boom")

    root = cap.span("invoke_agent solo")
    assert {child.name for child in cap.children(root)} == {"chat gpt-4.1-mini", "execute_tool add"}
    boom = cap.span("execute_tool explode")
    assert boom.attributes[sc.ERROR_TYPE] == "RuntimeError"
    assert boom.parent is None


def test_explicit_root_ignores_current_span():
    cap = capture()
    tel = cap.telemetry
    with tel.invocation(sc.Operation.INVOKE_AGENT, "outer"):
        detached = tel.start_invocation(sc.Operation.INVOKE_AGENT, "detached", parent=None)
        tel.end_invocation(detached)
    assert cap.span("invoke_agent detached").parent is None


def test_cost_aliases_are_opt_in():
    cap = capture(cost_attribute_aliases=["gen_ai.usage.cost"])
    tel = cap.telemetry
    tel.end_inference(tel.start_inference("gpt-4o-mini", "openai"), usage=Usage(input_tokens=1_000_000))
    assert cap.span("chat gpt-4o-mini").attributes["gen_ai.usage.cost"] == pytest.approx(0.15)
    plain = capture()
    plain.telemetry.end_inference(plain.telemetry.start_inference("gpt-4o-mini", "openai"), usage=Usage(1, 1))
    assert "gen_ai.usage.cost" not in plain.span("chat gpt-4o-mini").attributes


def test_price_schedule_uses_the_call_start_time():
    cap = capture()
    tel = cap.telemetry
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    early = tel.start_inference("gemini-3.8-flash", "gcp.gemini", start_time=ns(2026, 12, 20))
    tel.end_inference(early, usage=usage, end_time=ns(2026, 12, 20) + 1000)
    late = tel.start_inference("gemini-3.6-flash", "gcp.gemini", start_time=ns(2027, 2, 1))
    tel.end_inference(late, usage=usage, end_time=ns(2027, 2, 1) + 1000)
    assert cap.span("chat gemini-3.8-flash").attributes[sc.COST_TOTAL_USD] == pytest.approx(4.5)
    assert cap.span("chat gemini-3.6-flash").attributes[sc.COST_TOTAL_USD] == pytest.approx(9.0)


def test_telemetry_works_on_the_global_provider_without_setup():
    tel = GenAITelemetry()
    span = tel.start_inference("gpt-4o-mini", "openai")
    tel.end_inference(span, usage=Usage(input_tokens=1, output_tokens=1))
