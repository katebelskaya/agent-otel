"""A8: GenAI metrics and the cost counter."""

from __future__ import annotations

import pytest

from agent_otel import Usage
from agent_otel import semconv as sc
from agent_otel.testing import capture


def test_metrics_for_a_small_run():
    cap = capture(metrics=True)
    tel = cap.telemetry
    agent = tel.start_invocation(sc.Operation.INVOKE_AGENT, "planner")
    call = tel.start_inference("gpt-4o-mini", "openai", parent=agent)
    tel.end_inference(
        call,
        usage=Usage(
            input_tokens=1000, output_tokens=200, cache_read_input_tokens=400, reasoning_output_tokens=50
        ),
    )
    failed = tel.start_inference("gpt-4o-mini", "openai", parent=agent)
    tel.end_inference(failed, error=TimeoutError("slow"))
    tool = tel.start_tool("get_weather", parent=agent)
    tel.end_tool(tool)
    tel.end_invocation(agent)

    durations = cap.metric(sc.METRIC_INFERENCE_DURATION)
    assert sum(point.count for point in durations) == 2
    ok = next(p for p in durations if sc.ERROR_TYPE not in p.attributes)
    assert ok.attributes[sc.GEN_AI_OPERATION_NAME] == "chat"
    assert ok.attributes[sc.GEN_AI_PROVIDER_NAME] == "openai"
    assert ok.attributes[sc.GEN_AI_REQUEST_MODEL] == "gpt-4o-mini"
    err = next(p for p in durations if sc.ERROR_TYPE in p.attributes)
    assert err.attributes[sc.ERROR_TYPE] == "TimeoutError"

    def total(name):
        return sum(point.value for point in cap.metric(name))

    assert total(sc.METRIC_USAGE_INPUT_TOKENS) == 1000
    assert total(sc.METRIC_USAGE_OUTPUT_TOKENS) == 200
    assert total(sc.METRIC_USAGE_CACHE_READ_INPUT_TOKENS) == 400
    assert total(sc.METRIC_USAGE_REASONING_OUTPUT_TOKENS) == 50
    # 600 uncached * 0.15 + 400 cached * 0.075 + 200 out * 0.60, per 1M
    assert total(sc.METRIC_COST) == pytest.approx(0.00024)
    assert sum(p.count for p in cap.metric(sc.METRIC_EXECUTE_TOOL_DURATION)) == 1
    agent_points = cap.metric(sc.METRIC_INVOKE_AGENT_DURATION)
    assert agent_points[0].attributes[sc.GEN_AI_AGENT_NAME] == "planner"


def test_no_meter_provider_means_no_metrics():
    cap = capture()
    tel = cap.telemetry
    tel.end_inference(tel.start_inference("gpt-4o-mini", "openai"), usage=Usage(1, 1))
    assert cap.metric(sc.METRIC_INFERENCE_DURATION) == []
