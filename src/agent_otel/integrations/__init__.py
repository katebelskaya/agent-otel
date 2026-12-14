"""One module per agent SDK. Each imports its SDK lazily, so `import agent_otel` needs none of them.

| SDK | Entry point |
|---|---|
| OpenAI Agents SDK | `openai_agents.instrument_openai_agents(telemetry)` |
| LangGraph | `langgraph.AgentOtelCallbackHandler(telemetry)` in `config={"callbacks": [...]}` |
| Google ADK | `google_adk.AgentOtelPlugin(telemetry)` in `Runner(plugins=[...])` |
| Claude Agent SDK | `claude_agent_sdk.ClaudeAgentTracer(telemetry)` around `query()` |
| Microsoft Agent Framework | `agent_framework.agent_otel_middleware(telemetry)` in `Agent(middleware=...)` |
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from functools import wraps
from typing import Any, TypeVar

logger = logging.getLogger("agent_otel")

F = TypeVar("F", bound=Callable[..., Any])


def never_raise(func: F) -> F:
    """Telemetry must not break the instrumented application: log and swallow errors from SDK hooks.

    Works for plain and async hooks; a failed hook returns None, which every SDK here reads as "no change".
    """
    if inspect.iscoroutinefunction(func):

        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return await func(*args, **kwargs)
            except Exception:  # pragma: no cover - only reached on an SDK change
                logger.debug("agent_otel: hook %s failed", func.__qualname__, exc_info=True)
                return None

        return async_wrapper  # type: ignore[return-value]

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except Exception:  # pragma: no cover - only reached on an SDK change
            logger.debug("agent_otel: hook %s failed", func.__qualname__, exc_info=True)
            return None

    return wrapper  # type: ignore[return-value]
