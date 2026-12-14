"""A15: the demo runs end to end offline and writes traces, trees and the results table."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("agents")
pytest.importorskip("langgraph")
pytest.importorskip("google.adk")
pytest.importorskip("claude_agent_sdk")
pytest.importorskip("agent_framework_openai")

from demo.__main__ import main
from demo.scenarios import SCENARIOS


def test_demo_writes_traces_and_results(tmp_path, capsys):
    assert main(["--quiet", "--runs", "50", "--out", str(tmp_path)]) == 0

    table = (tmp_path / "results.md").read_text()
    for scenario in SCENARIOS:
        assert f"| {scenario.sdk} |" in table
        lines = (tmp_path / "traces" / f"{scenario.key}.otlp.jsonl").read_text().splitlines()
        assert lines, scenario.key
        assert json.loads(lines[0])["resourceSpans"][0]["scopeSpans"][0]["scope"]["name"] == "agent_otel"
        assert (tmp_path / "trees" / f"{scenario.key}.txt").read_text().strip()
    rows = [line for line in table.splitlines() if line.startswith("| ") and line.endswith(" findings |")]
    assert len(rows) >= len(SCENARIOS)
    assert all("| 0 findings |" in row for row in rows)
    csv_lines = (tmp_path / "results.csv").read_text().splitlines()
    assert csv_lines[0].startswith("sdk,version,hook")
    assert "plain OpenTelemetry span" in table
