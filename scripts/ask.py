#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json

from agentic_rag_lab.agents.adaptive_rag import AdaptiveRagAgent
from agentic_rag_lab.agents.tool_agent import answer_tool_agent
from agentic_rag_lab.config import get_settings
from agentic_rag_lab.dataset import load_mini_dataset
from agentic_rag_lab.llm import MeteredLLM
from agentic_rag_lab.mcp_client import MCPToolClient
from agentic_rag_lab.models import Usage


async def run(question: str, method: str, top_k: int) -> None:
    settings = get_settings()
    docs, _ = load_mini_dataset(settings.data_dir / "mini_hotpot")
    known_titles = {doc.title for doc in docs}
    usage = Usage()
    llm = MeteredLLM(settings, usage)
    async with MCPToolClient(settings.index_dir, "hybrid_rerank", top_k) as mcp:
        if method == "tool_agent":
            answer = await answer_tool_agent(question, llm, mcp, usage, known_titles, top_k=top_k)
        else:
            answer = await AdaptiveRagAgent(llm, mcp, usage, top_k=top_k).answer(question, known_titles)
    print("\nAnswer:", answer.answer)
    print("Citations:", ", ".join(answer.citations) or "(none)")
    print("Queries:", json.dumps(answer.queries, ensure_ascii=False))
    print("Usage:", json.dumps(answer.usage.to_dict(), ensure_ascii=False))
    if answer.notes:
        print("Notes:", ", ".join(answer.notes))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the local research agent a question.")
    parser.add_argument("question")
    parser.add_argument("--method", choices=["tool_agent", "adaptive_rag"], default="adaptive_rag")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()
    asyncio.run(run(args.question, args.method, args.top_k))


if __name__ == "__main__":
    main()
