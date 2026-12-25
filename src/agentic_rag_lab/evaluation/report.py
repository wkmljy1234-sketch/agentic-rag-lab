from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DISPLAY = {
    "direct": "Direct LLM",
    "dense_rag": "Dense RAG",
    "hybrid_rag": "Hybrid RAG (RRF)",
    "hybrid_rerank_rag": "Hybrid + rerank RAG",
    "tool_agent": "Tool-calling agent",
    "adaptive_rag": "Adaptive RAG graph",
}


def _pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def write_markdown_report(run_dir: Path) -> Path:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["methods"]
    records = [json.loads(line) for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = [
        "# Experiment report: fixed versus adaptive retrieval",
        "",
        f"- Run: `{config['created_at']}`",
        f"- Chat model: `{config['chat_model']}` at temperature {config['temperature']}",
        f"- Local retrieval: `{config['embedding_model']}` embeddings + `{config['reranker_model']}` cross-encoder",
        f"- Evaluation set: {config['question_count']} HotpotQA validation questions in a pooled, closed corpus of {config['document_count']} documents",
        f"- Retrieval depth: top-{config['top_k']}; adaptive agents limited to {config['max_retrieval_rounds']} retrieval rounds",
        "",
        "This is a small diagnostic benchmark built from public HotpotQA distractor rows. It is not the official full-wiki split and must not be compared with leaderboard scores.",
        "",
        "## Main results",
        "",
        "| Method | n | Success | EM | Answer F1 | Gold-title coverage | First-round recall@k | Citation recall | LLM calls | Tool calls | Input tokens | Output tokens | Mean latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, row in summary.items():
        lines.append(
            f"| {DISPLAY.get(method, method)} | {row['n']} | {_pct(row['success_rate'], 0)} | {_pct(row['answer_em'])} | "
            f"{_pct(row['answer_f1'])} | {_pct(row['gold_title_coverage'])} | {_pct(row['first_round_recall'])} | "
            f"{_pct(row['citation_recall'])} | {_num(row['llm_calls_mean'])} | {_num(row['tool_calls_mean'])} | "
            f"{_num(row['input_tokens_mean'], 0)} | {_num(row['output_tokens_mean'], 0)} | {_num(row['latency_ms_mean'], 0)} |"
        )
    lines.extend(
        [
            "",
            "`Gold-title coverage` counts the fraction of HotpotQA supporting titles retrieved at least once across the whole run. `First-round recall@k` uses only the first search result. `Citation recall` measures how many supporting titles appear in valid cited titles; it is not a full semantic faithfulness judgment.",
            "",
            "## Per-question outcomes",
            "",
            "| Method | Question type | n | EM | F1 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[(row["method"], row["question_type"])].append(row)
    for (method, qtype), rows in sorted(groups.items()):
        lines.append(
            f"| {DISPLAY.get(method, method)} | {qtype} | {len(rows)} | {_pct(sum(r['em'] for r in rows) / len(rows))} | {_pct(sum(r['f1'] for r in rows) / len(rows))} |"
        )
    lines.extend(["", "## Low-scoring cases for inspection", ""])
    weak = [row for row in records if row["f1"] < 0.5]
    if not weak:
        lines.append("No records with answer F1 below 0.50 in this run.")
    else:
        lines.extend(["| Method | Question | Gold answer | Predicted answer | F1 | Notes |", "|---|---|---|---|---:|---|"])
        for row in weak:
            note = "; ".join(row.get("notes") or [])
            question = row["question"].replace("|", "\\|")[:140]
            gold = str(row["gold_answer"]).replace("|", "\\|")[:80]
            pred = str(row["predicted_answer"] or "(empty)").replace("|", "\\|")[:100]
            lines.append(f"| {DISPLAY.get(row['method'], row['method'])} | {question} | {gold} | {pred} | {row['f1']:.2f} | {note} |")
    lines.extend(
        [
            "",
            "## Interpretation guide",
            "",
            "- Compare answer quality and resource use together: iterative retrieval can improve evidence coverage while adding latency, tokens, and tool calls.",
            "- The closed corpus changes retrieval difficulty compared with full Wikipedia; use these results to study relative behavior on this controlled snapshot.",
            "- With a small question count and one run per configuration, report absolute differences cautiously and inspect individual traces before drawing broad conclusions.",
            "",
        ]
    )
    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
