from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import CrossEncoderReranker, EmbeddingBackend
from .models import Document, RetrievalHit
from .text import tokenize


VALID_MODES = {"dense", "hybrid", "hybrid_rerank"}


@dataclass
class Retriever:
    docs: list[Document]
    embeddings: EmbeddingBackend
    matrix: np.ndarray
    reranker: CrossEncoderReranker | None = None
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if len(self.docs) != len(self.matrix):
            raise ValueError("document and embedding counts differ")
        self.by_id = {doc.doc_id: doc for doc in self.docs}
        self.by_title = {doc.title.lower(): doc for doc in self.docs}
        self.bm25 = BM25Okapi([tokenize(f"{doc.title} {doc.text}") for doc in self.docs])

    @classmethod
    def build(
        cls,
        docs: list[Document],
        embeddings: EmbeddingBackend,
        reranker: CrossEncoderReranker | None = None,
    ) -> "Retriever":
        texts = [f"{doc.title}. {doc.text}" for doc in docs]
        matrix = embeddings.embed_documents(texts).astype(np.float32)
        # Guard against a backend returning unnormalized vectors.
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return cls(docs=docs, embeddings=embeddings, matrix=matrix / norms, reranker=reranker)

    def search(self, query: str, top_k: int = 4, mode: str = "hybrid_rerank") -> list[RetrievalHit]:
        if mode not in VALID_MODES:
            raise ValueError(f"unknown retrieval mode: {mode}")
        if not query.strip():
            raise ValueError("query must not be empty")
        if mode == "hybrid_rerank" and self.reranker is None:
            raise RuntimeError("hybrid_rerank requires a loaded reranker")
        top_k = max(1, min(int(top_k), len(self.docs)))
        query_vec = self.embeddings.embed_query(query).astype(np.float32)
        dense_all = self.matrix @ query_vec
        lexical_all = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        dense_order = np.argsort(-dense_all, kind="stable")
        lexical_order = np.argsort(-lexical_all, kind="stable")

        if mode == "dense":
            selected = [(int(i), float(dense_all[i])) for i in dense_order[:top_k]]
            hits = [
                RetrievalHit(
                    doc_id=self.docs[i].doc_id,
                    title=self.docs[i].title,
                    text=self.docs[i].text,
                    score=score,
                    rank=rank,
                    dense_score=float(dense_all[i]),
                )
                for rank, (i, score) in enumerate(selected, start=1)
            ]
            return hits

        dense_rank = {int(doc_index): rank for rank, doc_index in enumerate(dense_order, start=1)}
        lexical_rank = {
            int(doc_index): rank for rank, doc_index in enumerate(lexical_order, start=1)
        }
        candidate_k = min(len(self.docs), max(12, top_k * 4))
        candidates = set(int(i) for i in dense_order[:candidate_k])
        candidates.update(int(i) for i in lexical_order[:candidate_k])
        fused = []
        for i in candidates:
            score = 1.0 / (self.rrf_k + dense_rank[i]) + 1.0 / (self.rrf_k + lexical_rank[i])
            fused.append((i, score))
        fused.sort(key=lambda pair: (-pair[1], pair[0]))

        if mode == "hybrid":
            return [
                RetrievalHit(
                    doc_id=self.docs[i].doc_id,
                    title=self.docs[i].title,
                    text=self.docs[i].text,
                    score=score,
                    rank=rank,
                    dense_score=float(dense_all[i]),
                    lexical_score=float(lexical_all[i]),
                )
                for rank, (i, score) in enumerate(fused[:top_k], start=1)
            ]

        rerank_pool = fused[:candidate_k]
        rerank_scores = self.reranker.scores(
            query, [f"{self.docs[i].title}. {self.docs[i].text}" for i, _ in rerank_pool]
        )
        rescored = sorted(
            zip(rerank_pool, rerank_scores, strict=True),
            key=lambda item: (-item[1], item[0][1]),
        )
        return [
            RetrievalHit(
                doc_id=self.docs[i].doc_id,
                title=self.docs[i].title,
                text=self.docs[i].text,
                score=float(rerank_score),
                rank=rank,
                dense_score=float(dense_all[i]),
                lexical_score=float(lexical_all[i]),
                rerank_score=float(rerank_score),
            )
            for rank, ((i, _), rerank_score) in enumerate(rescored[:top_k], start=1)
        ]

    def get_document(self, title_or_id: str) -> Document | None:
        return self.by_id.get(title_or_id) or self.by_title.get(title_or_id.lower())


def save_index(retriever: Retriever, directory: Path, metadata: dict[str, object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "dense_embeddings.npy", retriever.matrix)
    with (directory / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for doc in retriever.docs:
            handle.write(json.dumps(doc.__dict__, ensure_ascii=False) + "\n")
    manifest = {
        **metadata,
        "embedding_model": retriever.embeddings.name,
        "embedding_dimension": int(retriever.matrix.shape[1]),
        "document_count": len(retriever.docs),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_index(directory: Path, embeddings: EmbeddingBackend, reranker: CrossEncoderReranker | None = None) -> Retriever:
    with (directory / "documents.jsonl").open(encoding="utf-8") as handle:
        docs = [Document(**json.loads(line)) for line in handle if line.strip()]
    matrix = np.load(directory / "dense_embeddings.npy")
    return Retriever(docs=docs, embeddings=embeddings, matrix=matrix, reranker=reranker)
