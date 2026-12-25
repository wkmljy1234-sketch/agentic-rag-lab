from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..llm import MeteredLLM
from ..mcp_client import MCPToolClient
from ..models import AgentAnswer, Usage
from ..text import extract_citations, normalize_title, strip_citations


DIRECT_SYSTEM = """You answer short factual questions. Reply with only the exact short answer and no explanation.
For every yes/no question, reply exactly one lowercase word: yes or no.
If you do not know, still give your best short guess."""

RAG_SYSTEM = """You answer questions using only the retrieved evidence below.
Give only the exact short final answer on the first line, without explanation. For yes/no questions
the first line must be exactly one lowercase word: yes or no. On the next line write exactly:
Sources: [Exact Title 1]; [Exact Title 2]
Cite only titles that appear in the evidence. Do not use outside knowledge."""


def _evidence_text(hits: list[dict[str, Any]]) -> str:
    blocks = []
    for index, hit in enumerate(hits, start=1):
        blocks.append(f"Evidence {index} — [{hit['title']}]\n{hit['text']}")

    return "\n\n".join(blocks)


def parse_answer(raw: str, known_titles: set[str]) -> tuple[str, list[str]]:
    normalized_to_title = {normalize_title(title): title for title in known_titles}
    citations: list[str] = []
    for cited in extract_citations(raw):
        canonical = normalized_to_title.get(normalize_title(cited))
        if canonical and canonical not in citations:
            citations.append(canonical)
    without_sources = re_split_sources(raw)
    answer = strip_citations(without_sources).strip()
    if answer.lower().startswith("answer:"):
        answer = answer.split(":", 1)[1].strip()
    return answer, citations


def re_split_sources(raw: str) -> str:
    lowered = raw.lower()
    positions = [pos for marker in ("\nsources:", "\ncite:", "\nsource:") if (pos := lowered.rfind(marker)) >= 0]
    return raw[: min(positions)] if positions else raw


async def answer_direct(
    question: str, llm: MeteredLLM, usage: Usage, known_titles: set[str]
) -> AgentAnswer:
    reply = await llm.invoke(
        [SystemMessage(content=DIRECT_SYSTEM), HumanMessage(content=question)]
    )
    answer, citations = parse_answer(reply.content, known_titles)
    return AgentAnswer(
        method="direct",
        answer=answer,
        citations=citations,
        usage=usage,
        steps=[{"type": "llm", "node": "answer", "latency_ms": round(reply.elapsed_ms, 2)}],
    )


async def answer_fixed_rag(
    question: str,
    llm: MeteredLLM,
    mcp: MCPToolClient,
    usage: Usage,
    known_titles: set[str],
    *,
    method: str,
    top_k: int,
) -> AgentAnswer:
    payload, tool_ms = await mcp.call_tool("search_corpus", {"query": question, "top_k": top_k})
    usage.add_tool(tool_ms)
    hits = list(payload.get("hits", []))
    titles = [str(hit["title"]) for hit in hits]
    prompt = f"Question: {question}\n\nRetrieved evidence:\n{_evidence_text(hits)}"
    reply = await llm.invoke([SystemMessage(content=RAG_SYSTEM), HumanMessage(content=prompt)])
    answer, citations = parse_answer(reply.content, known_titles)
    return AgentAnswer(
        method=method,
        answer=answer,
        citations=citations,
        usage=usage,
        retrieved_titles=titles,
        first_round_titles=list(titles),
        queries=[question],
        steps=[
            {
                "type": "tool",
                "node": "retrieve",
                "name": "search_corpus",
                "latency_ms": round(tool_ms, 2),
                "titles": titles,
                "payload_shape": list(payload.keys()),
            },
            {"type": "llm", "node": "answer", "latency_ms": round(reply.elapsed_ms, 2)},
        ],
    )
