"""A scripted Gemini model for Google ADK, for offline runs.

    llm = ScriptedGeminiLlm(model="gemini-3.8-flash", responses=[
        gemini_response("gemini-3.8-flash", calls=[("fc-1", "transfer_to_agent", {"agent_name": "planner"})],
                        prompt_tokens=640, candidates_tokens=11),
    ])
    agent = LlmAgent(name="triage", model=llm, ...)

ADK's own tests replace the model the same way: a `BaseLlm` subclass that yields `LlmResponse` objects.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterable, Mapping
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import Field, PrivateAttr


def gemini_response(
    model: str,
    *,
    text: str | None = None,
    calls: Iterable[tuple[str, str, Mapping[str, Any]]] = (),
    prompt_tokens: int = 0,
    candidates_tokens: int = 0,
    thoughts_tokens: int = 0,
    cached_tokens: int = 0,
    finish_reason: types.FinishReason = types.FinishReason.STOP,
) -> LlmResponse:
    """An LlmResponse shaped like the Gemini API returns it, with usage metadata."""
    parts = [types.Part(text=text)] if text else []
    parts += [
        types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=dict(args)))
        for call_id, name, args in calls
    ]
    usage = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt_tokens,
        candidates_token_count=candidates_tokens,
        thoughts_token_count=thoughts_tokens or None,
        cached_content_token_count=cached_tokens or None,
        total_token_count=prompt_tokens + candidates_tokens + thoughts_tokens,
    )
    return LlmResponse(
        content=types.Content(role="model", parts=parts),
        usage_metadata=usage,
        model_version=model,
        finish_reason=finish_reason,
    )


class ScriptedGeminiLlm(BaseLlm):
    """Yields its scripted responses in order, one per model call."""

    responses: list[LlmResponse] = Field(default_factory=list)
    requests: list[LlmRequest] = Field(default_factory=list)
    _next: int = PrivateAttr(default=0)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.requests.append(llm_request)
        if self._next >= len(self.responses):
            raise RuntimeError(f"{self.model}: the script has no response left")
        response = self.responses[self._next].model_copy(deep=True)
        self._next += 1
        yield response
