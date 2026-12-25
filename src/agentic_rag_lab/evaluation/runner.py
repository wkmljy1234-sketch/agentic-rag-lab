from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from ..agents.adaptive_rag import AdaptiveRagAgent
from ..agents.baselines import answer_direct, answer_fixed_rag
from ..agents.tool_agent import answer_tool_agent
from ..config import Settings
from ..dataset import load_mini_dataset
from ..llm import MeteredLLM
from ..mcp_client import MCPToolClient
from ..models import AgentAnswer, Document, EvaluationRecord, Question, Usage
from ..text import exact_match, token_f1
from .metrics import average, citation_recall, title_coverage


METHOD_ORDER = [
    "direct",
    "dense_rag",
    "hybrid_rag",
    "hybrid_rerank_rag",
    "tool_agent",
    "adaptive_rag",
]

FIXED_MODES = {
    "dense_rag": "dense",
    "hybrid_rag": "hybrid",
    "hybrid_rerank_rag": "hybrid_rerank",
}


def _record(
    question: Question,
    method: str,
    answer: AgentAnswer,
    latency_ms: float,
) -> EvaluationRecord:
    coverage = (
        title_coverage(question.gold_titles, answer.retrieved_titles)
        if answer.retrieved_titles or method != "direct"
        else None
    )
    first_recall = (
        title_coverage(question.gold_titles, answer.first_round_titles)
        if answer.first_round_titles
        else None
    )
    cit_recall = citation_recall(question.gold_titles, answer.citations)
    return EvaluationRecord(
        question_id=question.question_id,
        method=method,
        question=question.question,
        gold_answer=question.answer,
        predicted_answer=answer.answer,
        question_type=question.question_type,
        level=question.level,
        gold_titles=question.gold_titles,
        em=exact_match(answer.answer, question.answer),
        f1=token_f1(answer.answer, question.answer),
        gold_title_coverage=coverage,
        first_round_recall=first_recall,
        citation_recall=cit_recall,
        usage=answer.usage.to_dict(),
        latency_ms=latency_ms,
        retrieved_titles=answer.retrieved_titles,
        citations=answer.citations,
        queries=answer.queries,
        steps=answer.steps,
        status=answer.status,
        notes=answer.notes,
    )


def _error_record(question: Question, method: str, error: Exception, latency_ms: float, usage: Usage) -> EvaluationRecord:
    return EvaluationRecord(
        question_id=question.question_id,
        method=method,
        question=question.question,
        gold_answer=question.answer,
        predicted_answer="",
        question_type=question.question_type,
        level=question.level,
        gold_titles=question.gold_titles,
        em=0.0,
        f1=0.0,
        gold_title_coverage=0.0 if method != "direct" else None,
        first_round_recall=0.0 if method != "direct" else None,
        citation_recall=0.0 if method != "direct" else None,
        usage=usage.to_dict(),
        latency_ms=latency_ms,
        retrieved_titles=[],
        citations=[],
        queries=[],
        steps=[],
        status="error",
        notes=[f"{type(error).__name__}: {str(error)[:300]}"],
    )


async def _answer_one(
    method: str,
    question: Question,
    settings: Settings,
    known_titles: set[str],
    mcp: MCPToolClient | None,
    *,
    top_k: int,
    max_retrieval_rounds: int,
    max_tool_rounds: int,
) -> AgentAnswer:
    usage = Usage()
    llm = MeteredLLM(settings, usage)
    if method == "direct":
        return await answer_direct(question.question, llm, usage, known_titles)
    if method in FIXED_MODES:
        assert mcp is not None
        return await answer_fixed_rag(
            question.question,
            llm,
            mcp,
            usage,
            known_titles,
            method=method,
            top_k=top_k,
        )
    assert mcp is not None
    if method == "tool_agent":
        return await answer_tool_agent(
            question.question,
            llm,
            mcp,
            usage,
            known_titles,
            top_k=top_k,
            max_tool_rounds=max_tool_rounds,
        )
    if method == "adaptive_rag":
        agent = AdaptiveRagAgent(
            llm,
            mcp,
            usage,
            top_k=top_k,
            max_retrieval_rounds=max_retrieval_rounds,
        )
        return await agent.answer(question.question, known_titles)
    raise ValueError(f"unknown method: {method}")


async def run_evaluation(
    settings: Settings,
    *,
    methods: list[str],
    limit: int,
    top_k: int = 4,
    max_retrieval_rounds: int = 3,
    max_tool_rounds: int = 5,
    run_name: str | None = None,
) -> tuple[Path, list[EvaluationRecord]]:
    unknown = [method for method in methods if method not in METHOD_ORDER]
    if unknown:
        raise ValueError(f"unknown methods: {unknown}")
    docs, questions = load_mini_dataset(settings.data_dir / "mini_hotpot")
    questions = questions[:limit]
    known_titles = {doc.title for doc in docs}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = settings.artifacts_dir / "evaluations" / (run_name or stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "mini_hotpot_closed_corpus",
        "dataset_note": "First validation rows from hotpotqa/hotpot_qa distractor; pooled contexts. Not an official leaderboard split.",
        "question_count": len(questions),
        "document_count": len(docs),
        "chat_model": settings.deepseek_chat_model,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "methods": methods,
        "top_k": top_k,
        "max_retrieval_rounds": max_retrieval_rounds,
        "max_tool_rounds": max_tool_rounds,
        "temperature": settings.llm_temperature,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    records: list[EvaluationRecord] = []
    for method in methods:
        print(f"[method] {method}: {len(questions)} questions", flush=True)
        mode = FIXED_MODES.get(method, "hybrid_rerank")
        if method == "direct":
            for index, question in enumerate(questions, start=1):
                usage = Usage()
                started = time.perf_counter()
                try:
                    answer = await _answer_one(
                        method, question, settings, known_titles, None,
                        top_k=top_k, max_retrieval_rounds=max_retrieval_rounds, max_tool_rounds=max_tool_rounds,
                    )
                    record = _record(question, method, answer, (time.perf_counter() - started) * 1000)
                except Exception as error:
                    record = _error_record(question, method, error, (time.perf_counter() - started) * 1000, usage)
                records.append(record)
                print(f"  {index:02d}/{len(questions)} f1={record.f1:.2f} status={record.status}", flush=True)
                _append_jsonl(run_dir / "results.jsonl", record.to_dict())
        else:
            async with MCPToolClient(settings.index_dir, mode, top_k) as mcp:
                for index, question in enumerate(questions, start=1):
                    usage = Usage()
                    started = time.perf_counter()
                    try:
                        answer = await _answer_one(
                            method, question, settings, known_titles, mcp,
                            top_k=top_k, max_retrieval_rounds=max_retrieval_rounds, max_tool_rounds=max_tool_rounds,
                        )
                        record = _record(question, method, answer, (time.perf_counter() - started) * 1000)
                    except Exception as error:
                        record = _error_record(question, method, error, (time.perf_counter() - started) * 1000, usage)
                    records.append(record)
                    print(
                        f"  {index:02d}/{len(questions)} f1={record.f1:.2f} "
                        f"coverage={record.gold_title_coverage} status={record.status} "
                        f"llm_calls={record.usage['llm_calls']} tool_calls={record.usage['tool_calls']}",
                        flush=True,
                    )
                    _append_jsonl(run_dir / "results.jsonl", record.to_dict())
    summary = summarize(records, methods)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir, records


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def summarize(records: list[EvaluationRecord], methods: list[str]) -> dict[str, Any]:
    by_method: dict[str, Any] = {}
    for method in methods:
        rows = [record for record in records if record.method == method]
        if not rows:
            continue
        by_method[method] = {
            "n": len(rows),
            "success_rate": mean(record.status == "ok" for record in rows),
            "answer_em": mean(record.em for record in rows),
            "answer_f1": mean(record.f1 for record in rows),
            "gold_title_coverage": average(record.gold_title_coverage for record in rows),
            "first_round_recall": average(record.first_round_recall for record in rows),
            "citation_recall": average(record.citation_recall for record in rows),
            "llm_calls_mean": mean(record.usage["llm_calls"] for record in rows),
            "tool_calls_mean": mean(record.usage["tool_calls"] for record in rows),
            "input_tokens_mean": mean(record.usage["input_tokens"] for record in rows),
            "output_tokens_mean": mean(record.usage["output_tokens"] for record in rows),
            "latency_ms_mean": mean(record.latency_ms for record in rows),
            "latency_ms_p50": _percentile([record.latency_ms for record in rows], 0.5),
            "latency_ms_p95": _percentile([record.latency_ms for record in rows], 0.95),
        }
    return {"methods": by_method}


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction
