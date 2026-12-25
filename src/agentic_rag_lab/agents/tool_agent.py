from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from ..llm import MeteredLLM
from ..mcp_client import MCPToolClient
from ..models import AgentAnswer, Usage
from .baselines import parse_answer


TOOL_SYSTEM = """You are a careful research agent answering multi-hop questions with tools.
Use search_corpus to find evidence. You may search more than once with focused queries when the
first results do not bridge both hops. Use calculator for arithmetic when needed. Do not invent
document titles. When ready, give only the exact short answer, without explanation. For yes/no
questions use exactly one lowercase word: yes or no. Then write a new line exactly:
Sources: [Exact Title 1]; [Exact Title 2]
Use only titles returned by tools."""


async def answer_tool_agent(
    question: str,
    llm: MeteredLLM,
    mcp: MCPToolClient,
    usage: Usage,
    known_titles: set[str],
    *,
    top_k: int = 4,
    max_tool_rounds: int = 5,
) -> AgentAnswer:
    messages: list[Any] = [SystemMessage(content=TOOL_SYSTEM), HumanMessage(content=question)]
    steps: list[dict[str, Any]] = []
    retrieved_titles: list[str] = []
    first_round_titles: list[str] = []
    queries: list[str] = []
    notes: list[str] = []
    final_raw = ""
    saw_search = False
    for round_index in range(max_tool_rounds + 1):
        allow_tools = round_index < max_tool_rounds
        reply = await llm.invoke(messages, tools=mcp.tool_definitions if allow_tools else None)
        steps.append(
            {
                "type": "llm",
                "node": "tool_agent",
                "round": round_index + 1,
                "latency_ms": round(reply.elapsed_ms, 2),
                "tool_call_count": len(reply.tool_calls),
            }
        )
        messages.append(reply.ai_message)
        if not reply.tool_calls:
            final_raw = reply.content
            break
        for call in reply.tool_calls:
            name = str(call.get("name", ""))
            arguments = call.get("args") or {}
            if not isinstance(arguments, dict):
                arguments = {"input": arguments}
            if name == "search_corpus":
                arguments.setdefault("top_k", top_k)
            try:
                payload, tool_ms = await mcp.call_tool(name, arguments)
                usage.add_tool(tool_ms)
                content = json.dumps(payload, ensure_ascii=False)
                titles: list[str] = []
                if name == "search_corpus":
                    saw_search = True
                    query = str(arguments.get("query", ""))
                    if query:
                        queries.append(query)
                    hits = payload.get("hits", [])
                    titles = [str(hit.get("title", "")) for hit in hits]
                    if not first_round_titles and titles:
                        first_round_titles = list(titles)
                    for title in titles:
                        if title and title not in retrieved_titles:
                            retrieved_titles.append(title)
                steps.append(
                    {
                        "type": "tool",
                        "node": "tool_agent",
                        "round": round_index + 1,
                        "name": name,
                        "arguments": arguments,
                        "latency_ms": round(tool_ms, 2),
                        "titles": titles,
                    }
                )
            except Exception as error:  # Tool failure is returned to the model for recovery.
                content = json.dumps({"error": str(error)})
                notes.append(f"tool_error:{name}")
                steps.append(
                    {
                        "type": "tool_error",
                        "node": "tool_agent",
                        "round": round_index + 1,
                        "name": name,
                        "error": str(error)[:300],
                    }
                )
            messages.append(
                ToolMessage(content=content, tool_call_id=str(call.get("id", "")), name=name)
            )
        if round_index == max_tool_rounds:
            notes.append("max_tool_rounds_reached")
    if not final_raw:
        # The loop normally obtains a final message on the tools-disabled turn.
        reply = await llm.invoke(messages)
        final_raw = reply.content
        steps.append(
            {
                "type": "llm",
                "node": "tool_agent_final",
                "latency_ms": round(reply.elapsed_ms, 2),
                "tool_call_count": 0,
            }
        )
    if not saw_search:
        notes.append("no_retrieval_call")
    answer, citations = parse_answer(final_raw, known_titles)
    return AgentAnswer(
        method="tool_agent",
        answer=answer,
        citations=citations,
        usage=usage,
        retrieved_titles=retrieved_titles,
        first_round_titles=first_round_titles,
        queries=queries,
        steps=steps,
        notes=notes,
    )
