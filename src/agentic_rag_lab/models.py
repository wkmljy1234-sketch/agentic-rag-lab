from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str = "hotpotqa"


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    answer: str
    question_type: str
    level: str
    gold_titles: list[str]


@dataclass
class RetrievalHit:
    doc_id: str
    title: str
    text: str
    score: float
    rank: int
    dense_score: float | None = None
    lexical_score: float | None = None
    rerank_score: float | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "score": round(float(self.score), 6),
            "rank": self.rank,
        }


@dataclass
class Usage:
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    llm_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0

    def add_llm(self, *, input_tokens: int, output_tokens: int, reasoning_tokens: int, ms: float) -> None:
        self.llm_calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.reasoning_tokens += reasoning_tokens
        self.llm_latency_ms += ms

    def add_tool(self, ms: float) -> None:
        self.tool_calls += 1
        self.tool_latency_ms += ms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentAnswer:
    method: str
    answer: str
    citations: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    retrieved_titles: list[str] = field(default_factory=list)
    first_round_titles: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    notes: list[str] = field(default_factory=list)


@dataclass
class EvaluationRecord:
    question_id: str
    method: str
    question: str
    gold_answer: str
    predicted_answer: str
    question_type: str
    level: str
    gold_titles: list[str]
    em: float
    f1: float
    gold_title_coverage: float | None
    first_round_recall: float | None
    citation_recall: float | None
    usage: dict[str, Any]
    latency_ms: float
    retrieved_titles: list[str]
    citations: list[str]
    queries: list[str]
    steps: list[dict[str, Any]]
    status: str
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
