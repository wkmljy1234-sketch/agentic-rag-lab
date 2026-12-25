#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json

from agentic_rag_lab.config import get_settings
from agentic_rag_lab.evaluation.report import write_markdown_report
from agentic_rag_lab.evaluation.runner import METHOD_ORDER, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled retrieval-agent comparisons.")
    parser.add_argument("--methods", nargs="+", default=METHOD_ORDER, choices=METHOD_ORDER)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-retrieval-rounds", type=int, default=3)
    parser.add_argument("--max-tool-rounds", type=int, default=5)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    settings = get_settings()
    run_dir, _ = asyncio.run(
        run_evaluation(
            settings,
            methods=args.methods,
            limit=args.limit,
            top_k=args.top_k,
            max_retrieval_rounds=args.max_retrieval_rounds,
            max_tool_rounds=args.max_tool_rounds,
            run_name=args.run_name,
        )
    )
    report = write_markdown_report(run_dir)
    print(f"\nResults: {run_dir}")
    print(f"Report:  {report}")
    print(json.dumps(json.loads((run_dir / "summary.json").read_text())["methods"], indent=2))


if __name__ == "__main__":
    main()
