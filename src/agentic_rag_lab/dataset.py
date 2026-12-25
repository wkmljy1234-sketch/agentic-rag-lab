from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Document, Question


def _slug(title: str) -> str:
    return "doc_" + "_".join(title.lower().replace("_", " ").split())[:90]


def build_mini_hotpot(limit: int = 12, split: str = "validation") -> tuple[list[Document], list[Question]]:
    """Create a closed-corpus mini benchmark from HotpotQA distractor rows.

    This is deliberately small and auditable. Scores are local corpus results, not
    official full-wiki HotpotQA leaderboard numbers.
    """
    from datasets import load_dataset

    rows = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"{split}[:{limit}]")
    docs: dict[str, Document] = {}
    questions: list[Question] = []
    for row in rows:
        titles = row["context"]["title"]
        sentences = row["context"]["sentences"]
        for title, parts in zip(titles, sentences, strict=True):
            doc_id = _slug(title)
            docs.setdefault(doc_id, Document(doc_id=doc_id, title=title, text=" ".join(parts)))
        gold_titles = []
        for item in row["supporting_facts"]["title"]:
            if item not in gold_titles:
                gold_titles.append(item)
        questions.append(
            Question(
                question_id=str(row["id"]),
                question=str(row["question"]),
                answer=str(row["answer"]),
                question_type=str(row["type"]),
                level=str(row["level"]),
                gold_titles=gold_titles,
            )
        )
    return list(docs.values()), questions


def save_mini_dataset(docs: list[Document], questions: list[Question], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc.__dict__, ensure_ascii=False) + "\n")
    with (directory / "questions.jsonl").open("w", encoding="utf-8") as handle:
        for question in questions:
            handle.write(json.dumps(question.__dict__, ensure_ascii=False) + "\n")


def load_mini_dataset(directory: Path) -> tuple[list[Document], list[Question]]:
    def read(name: str) -> list[dict[str, Any]]:
        with (directory / name).open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    docs = [Document(**row) for row in read("corpus.jsonl")]
    questions = [Question(**row) for row in read("questions.jsonl")]
    return docs, questions
