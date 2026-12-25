from __future__ import annotations

import argparse
import ast
import operator
from pathlib import Path
from typing import Any

from mcp.server import MCPServer

from .config import get_settings
from .embeddings import CrossEncoderReranker, SentenceTransformerEmbeddings
from .index import VALID_MODES, load_index


def _safe_calculator(expression: str) -> float:
    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent is too large")
            return float(binary[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in unary:
            return float(unary[type(node.op)](evaluate(node.operand)))
        raise ValueError("only arithmetic expressions are allowed")

    if len(expression) > 200:
        raise ValueError("expression is too long")
    return evaluate(ast.parse(expression, mode="eval"))


def build_server(index_dir: Path, mode: str, default_top_k: int) -> MCPServer:
    settings = get_settings()
    embeddings = SentenceTransformerEmbeddings(
        settings.embedding_model, settings.hf_home / "sentence-transformers"
    )
    reranker = None
    if mode == "hybrid_rerank":
        reranker = CrossEncoderReranker(
            settings.reranker_model, settings.hf_home / "cross-encoder"
        )
    retriever = load_index(index_dir, embeddings, reranker)
    mcp = MCPServer(
        name="agentic-rag-retrieval",
        instructions="Read-only tools for searching the evaluation corpus and doing exact arithmetic.",
        version="0.1.0",
        log_level="WARNING",
    )

    @mcp.tool(description="Search the indexed knowledge corpus. Returns ranked passages with titles.")
    def search_corpus(query: str, top_k: int | None = None) -> dict[str, Any]:
        k = default_top_k if top_k is None else max(1, min(int(top_k), 10))
        hits = retriever.search(query=query, top_k=k, mode=mode)
        return {"query": query, "mode": mode, "hits": [hit.to_public_dict() for hit in hits]}

    @mcp.tool(description="Fetch one indexed document by its exact title or document id.")
    def get_document(title_or_id: str) -> dict[str, Any]:
        doc = retriever.get_document(title_or_id)
        if doc is None:
            return {"found": False, "title_or_id": title_or_id}
        return {"found": True, "doc_id": doc.doc_id, "title": doc.title, "text": doc.text}

    @mcp.tool(description="Evaluate a basic arithmetic expression safely. Use for exact numeric calculations.")
    def calculator(expression: str) -> dict[str, Any]:
        try:
            return {"expression": expression, "value": _safe_calculator(expression)}
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as error:
            return {"expression": expression, "error": str(error)}

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP retrieval server")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=sorted(VALID_MODES), default="hybrid_rerank")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()
    build_server(args.index_dir, args.mode, args.top_k).run(transport="stdio")


if __name__ == "__main__":
    main()
