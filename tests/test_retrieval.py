import numpy as np
import pytest

from agentic_rag_lab.embeddings import HashingEmbeddings
from agentic_rag_lab.index import Retriever
from agentic_rag_lab.models import Document
from agentic_rag_lab.text import tokenize


class OverlapReranker:
    name = "overlap-test-reranker"

    def scores(self, query: str, passages: list[str]) -> list[float]:
        query_tokens = set(tokenize(query))
        return [float(len(query_tokens & set(tokenize(passage)))) for passage in passages]


@pytest.fixture
def retriever():
    docs = [
        Document("d1", "Refund Policy", "Refunds are processed within five business days."),
        Document("d2", "Shipping Guide", "Parcels normally arrive within three days."),
        Document("d3", "Warranty Terms", "The warranty covers manufacturing defects for one year."),
    ]
    return Retriever.build(docs, HashingEmbeddings(), reranker=OverlapReranker())


def test_three_retrieval_modes_return_ranked_hits(retriever):
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        hits = retriever.search("How long do refunds take?", top_k=2, mode=mode)
        assert len(hits) == 2
        assert hits[0].title == "Refund Policy"
        assert [hit.rank for hit in hits] == [1, 2]
        assert hits[0].text
    dense = retriever.search("refunds", top_k=1, mode="dense")[0]
    hybrid_reranked = retriever.search("refunds", top_k=1, mode="hybrid_rerank")[0]
    assert dense.dense_score is not None
    assert hybrid_reranked.rerank_score is not None
    assert hybrid_reranked.lexical_score is not None


def test_retrieval_validation_and_document_lookup(retriever):
    with pytest.raises(ValueError):
        retriever.search("refund", mode="made-up")
    with pytest.raises(ValueError):
        retriever.search("   ")
    assert retriever.get_document("refund policy").doc_id == "d1"
    assert retriever.get_document("missing") is None
    without_reranker = Retriever.build(retriever.docs, HashingEmbeddings())
    with pytest.raises(RuntimeError):
        without_reranker.search("refund", mode="hybrid_rerank")
