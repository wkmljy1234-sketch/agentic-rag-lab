from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from .config import Settings
from .models import Usage


SchemaT = TypeVar("SchemaT", bound=BaseModel)


@dataclass
class LLMReply:
    ai_message: AIMessage
    elapsed_ms: float

    @property
    def content(self) -> str:
        raw = self.ai_message.content
        if isinstance(raw, str):
            return raw
        if isinstance(raw, list):
            return "".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in raw)
        return str(raw)

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return list(self.ai_message.tool_calls or [])


class MeteredLLM:
    def __init__(self, settings: Settings, usage: Usage) -> None:
        self.usage = usage
        self.model = ChatOpenAI(
            model=settings.deepseek_chat_model,
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    def _record(self, ai: AIMessage, elapsed_ms: float) -> None:
        meta = ai.usage_metadata or {}
        output_details = meta.get("output_token_details") or {}
        self.usage.add_llm(
            input_tokens=int(meta.get("input_tokens", 0) or 0),
            output_tokens=int(meta.get("output_tokens", 0) or 0),
            reasoning_tokens=int(output_details.get("reasoning", 0) or 0),
            ms=elapsed_ms,
        )

    async def invoke(self, messages: list[BaseMessage], tools: list[Any] | None = None) -> LLMReply:
        model = self.model.bind_tools(tools) if tools else self.model
        started = time.perf_counter()
        ai = await model.ainvoke(messages)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if not isinstance(ai, AIMessage):
            raise TypeError(f"expected AIMessage, got {type(ai).__name__}")
        self._record(ai, elapsed_ms)
        return LLMReply(ai_message=ai, elapsed_ms=elapsed_ms)

    async def invoke_structured(
        self, messages: list[BaseMessage], schema: type[SchemaT]
    ) -> tuple[SchemaT, LLMReply]:
        model = self.model.bind_tools([schema])
        started = time.perf_counter()
        ai = await model.ainvoke(messages)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if not isinstance(ai, AIMessage):
            raise TypeError(f"expected AIMessage, got {type(ai).__name__}")
        self._record(ai, elapsed_ms)
        reply = LLMReply(ai_message=ai, elapsed_ms=elapsed_ms)
        if reply.tool_calls:
            arguments = reply.tool_calls[0].get("args", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            return schema.model_validate(arguments), reply
        text = reply.content.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        if fenced:
            text = fenced.group(1)
        return schema.model_validate_json(text), reply
