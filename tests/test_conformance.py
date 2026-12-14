"""A14 (seeded part): the conformance checker finds each kind of violation."""

from __future__ import annotations

from opentelemetry.trace import SpanKind, Status, StatusCode

from agent_otel import Usage
from agent_otel import semconv as sc
from agent_otel.conformance import check_spans
from agent_otel.testing import capture


def seeded_spans():
    cap = capture()
    raw = cap.provider.get_tracer("seeded")

    def emit(name, attrs, kind=SpanKind.INTERNAL, error=False):
        span = raw.start_span(name, kind=kind, attributes=attrs)
        if error:
            span.set_status(Status(StatusCode.ERROR, "failed"))
        span.end()

    emit("chatting", {sc.GEN_AI_OPERATION_NAME: "chatting"})  # C1
    emit(
        "chat gpt-4o", {sc.GEN_AI_OPERATION_NAME: "chat", sc.GEN_AI_REQUEST_MODEL: "gpt-4o"}, SpanKind.CLIENT
    )  # C2
    emit("invoke_agent", {sc.GEN_AI_OPERATION_NAME: "invoke_agent"})  # C3
    emit("tool call", {sc.GEN_AI_OPERATION_NAME: "execute_tool", sc.GEN_AI_TOOL_NAME: "x"})  # C4
    emit(
        "chat gpt-4o-mini",
        {
            sc.GEN_AI_OPERATION_NAME: "chat",
            sc.GEN_AI_PROVIDER_NAME: "openai",
            sc.GEN_AI_REQUEST_MODEL: "gpt-4o-mini",
            sc.GEN_AI_USAGE_INPUT_TOKENS: -5,
            sc.GEN_AI_USAGE_OUTPUT_TOKENS: 10,
            sc.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: 20,
        },
        SpanKind.CLIENT,
    )  # C5 twice
    emit(
        "execute_tool fail",
        {sc.GEN_AI_OPERATION_NAME: "execute_tool", sc.GEN_AI_TOOL_NAME: "fail"},
        error=True,
    )  # C6
    emit(
        "chat m",
        {
            sc.GEN_AI_OPERATION_NAME: "chat",
            sc.GEN_AI_PROVIDER_NAME: "acme",  # C9 (warning)
            sc.GEN_AI_REQUEST_MODEL: "m",
            "gen_ai.usage.cost": 0.1,  # C7
            sc.GEN_AI_INPUT_MESSAGES: (
                {"role": "user", "parts": ({"type": "text", "content": "hi"},)},
            ),  # C8
        },
        SpanKind.CLIENT,
    )
    emit(
        "execute_tool handoff",
        {
            sc.GEN_AI_OPERATION_NAME: "execute_tool",
            sc.GEN_AI_TOOL_NAME: "handoff",
            sc.GEN_AI_TRANSFER_MODE: "teleport",
        },
    )  # C4 (bad mode, no target)
    return cap.spans


def test_each_rule_fires():
    findings = check_spans(seeded_spans())
    rules = {f.rule for f in findings}
    assert rules == {"C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"}
    assert [f.severity for f in findings if f.rule == "C9"] == ["warning"]
    assert all(f.severity == "error" for f in findings if f.rule != "C9")
    assert sum(1 for f in findings if f.rule == "C5") == 2
    assert any("teleport" in f.message for f in findings if f.rule == "C4")


def test_clean_run_has_no_findings():
    cap = capture()
    tel = cap.telemetry
    with tel.invocation(sc.Operation.INVOKE_AGENT, "planner"):
        with tel.inference("gpt-4o-mini", "openai") as call:
            call.record(usage=Usage(input_tokens=10, output_tokens=2))
        with tel.tool("lookup"):
            pass
    assert check_spans(cap.spans) == []


def test_content_is_allowed_when_capture_is_on():
    cap = capture(capture_content=True)
    tel = cap.telemetry
    from agent_otel import content

    span = tel.start_inference("gpt-4o-mini", "openai", input_messages=[content.user("hi")])
    tel.end_inference(span)
    assert check_spans(cap.spans, capture_content=True) == []
    assert {f.rule for f in check_spans(cap.spans)} == {"C8"}
