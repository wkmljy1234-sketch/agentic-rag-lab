#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from agentic_rag_lab.config import PROJECT_ROOT, get_settings
from agentic_rag_lab.dataset import build_mini_hotpot, save_mini_dataset
from agentic_rag_lab.embeddings import CrossEncoderReranker, SentenceTransformerEmbeddings
from agentic_rag_lab.index import Retriever, save_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a small reproducible HotpotQA corpus and retrieval index.")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()
    settings = get_settings()
    data_dir = settings.data_dir / "mini_hotpot"
    started = time.perf_counter()
    if (data_dir / "questions.jsonl").exists() and (data_dir / "corpus.jsonl").exists():
        from agentic_rag_lab.dataset import load_mini_dataset

        docs, questions = load_mini_dataset(data_dir)
        print(f"reusing dataset snapshot: {len(docs)} documents, {len(questions)} questions")
    else:
        docs, questions = build_mini_hotpot(limit=args.limit, split=args.split)
        save_mini_dataset(docs, questions, data_dir)
        print(f"saved dataset snapshot: {len(docs)} documents, {len(questions)} questions")
    print("loading embedding model (first run downloads weights)...", flush=True)
    embeddings = SentenceTransformerEmbeddings(
        settings.embedding_model, settings.hf_home / "sentence-transformers"
    )
    print("loading cross-encoder reranker...", flush=True)
    reranker = CrossEncoderReranker(settings.reranker_model, settings.hf_home / "cross-encoder")
    print(f"embedding {len(docs)} documents...", flush=True)
    retriever = Retriever.build(docs, embeddings, reranker)
    save_index(
        retriever,
        settings.index_dir,
        {
            "dataset": "mini_hotpot_closed_corpus",
            "source": "hotpotqa/hotpot_qa:distractor",
            "split": args.split,
            "limit": len(questions),
            "reranker": settings.reranker_model,
        },
    )
    print(f"index saved to {settings.index_dir} in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
