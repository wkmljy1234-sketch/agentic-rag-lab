from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Protocol

import numpy as np


class EmbeddingBackend(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashingEmbeddings:
    """Dependency-free deterministic embeddings used only by fast unit tests."""

    name = "hashing-test-384"
    dimension = 384

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        pieces = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for piece in pieces:
            digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


class SentenceTransformerEmbeddings:
    name: str

    def __init__(self, model_name: str, cache_folder: Path, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=str(cache_folder),
        )
        self.dimension = int(self.model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        # The BGE v1.5 model card recommends this instruction for short English queries.
        query = f"Represent this sentence for searching relevant passages: {text}"
        vector = self.model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vector, dtype=np.float32)


class CrossEncoderReranker:
    def __init__(self, model_name: str, cache_folder: Path, device: str = "cpu") -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name, device=device, cache_folder=str(cache_folder))

    def scores(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        raw = self.model.predict([(query, passage) for passage in passages])
        return [float(value) for value in np.asarray(raw).reshape(-1)]
