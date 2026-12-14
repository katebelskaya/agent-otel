"""Live run: a real OpenAI Agents SDK agent, traced to the backend named in .env.

Needs OPENAI_API_KEY and an OTLP endpoint in .env (copy .env.example). This script calls a paid API, so the
tests and the demo never run it.

    uv run python examples/live_openai_agents.py
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import agent_otel
from agent_otel.integrations.openai_agents import instrument_openai_agents


def load_env(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines into the environment, without overriding what is already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


async def main() -> None:
    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set; copy .env.example to .env and fill it in")

    from agents import Agent, Runner, function_tool

    provider = agent_otel.configure(service_name="live-example")  # exporters, endpoint, headers from the env
    instrument_openai_agents(agent_otel.GenAITelemetry(tracer_provider=provider))

    @function_tool
    def get_weather(city: str) -> str:
        """Today's forecast for a city."""
        return f"{city}: sunny, 24 C"

    agent = Agent(
        name="Planner",
        instructions="Answer in one sentence.",
        model=os.environ.get("AGENT_OTEL_LIVE_MODEL", "gpt-6-luna"),
        tools=[get_weather],
    )
    result = await Runner.run(agent, "Is it a good day for a walk in Lisbon?")
    print(result.final_output)
    provider.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
