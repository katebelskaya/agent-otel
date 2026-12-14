"""A scripted LangChain chat model, for offline LangChain and LangGraph runs.

    model = ScriptedChatModel(model_name="gpt-6.1-terra", provider="openai",
                              responses=[ai_message("gpt-6.1-terra", content="Hi", input_tokens=12)])

The model reports `ls_provider` and `ls_model_name` like the real integrations do, so callbacks see the
same metadata they would see with ChatOpenAI or ChatAnthropic.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, PrivateAttr

_ids = itertools.count(1)


def ai_message(
    model: str,
    *,
    content: str = "",
    tool_calls: Iterable[tuple[str, str, Mapping[str, Any]]] = (),
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read: int = 0,
    cache_creation: int = 0,
    reasoning: int = 0,
    finish_reason: str | None = None,
    message_id: str | None = None,
) -> AIMessage:
    """An AIMessage shaped like a provider integration returns it, with usage and response metadata."""
    calls = [
        {"name": name, "args": dict(args), "id": call_id, "type": "tool_call"}
        for call_id, name, args in tool_calls
    ]
    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if cache_read or cache_creation:
        usage["input_token_details"] = {"cache_read": cache_read, "cache_creation": cache_creation}
    if reasoning:
        usage["output_token_details"] = {"reasoning": reasoning}
    return AIMessage(
        content=content,
        tool_calls=calls,
        usage_metadata=usage,  # type: ignore[arg-type]
        response_metadata={
            "model_name": model,
            "finish_reason": finish_reason or ("tool_calls" if calls else "stop"),
        },
        id=message_id or f"msg-mock-{next(_ids)}",
    )


class ScriptedChatModel(BaseChatModel):
    """Returns its scripted messages in order; `bind_tools` keeps the script."""

    model_name: str
    provider: str = "openai"
    responses: list[AIMessage] = Field(default_factory=list)
    _next: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted-chat"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._next >= len(self.responses):
            raise RuntimeError(f"{self.model_name}: the script has no response left")
        message = self.responses[self._next].model_copy()
        self._next += 1
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = self.provider
        params["ls_model_name"] = self.model_name
        return params
