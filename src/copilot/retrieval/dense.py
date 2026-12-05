"""Dense (semantic) retrieval: multilingual embeddings + cosine similarity.

Two pieces:
  * :class:`E5Embedder` wraps a sentence-transformers bi-encoder.
  * :class:`DenseIndex` holds the passage matrix and does the search.

With ~1,000 passages a brute-force matrix product takes well under a
millisecond, so a vector database would add moving parts and no speed.
The matrix is cached on disk and rebuilt only if the model or the chunks
change (see the fingerprint).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    """Anything that turns text into L2-normalised vectors.

    Declared as a Protocol so tests can plug in a tiny fake embedder and
    the real model can be swapped without touching the retriever.
    """

    name: str

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...


class E5Embedder:
    """Sentence-transformers bi-encoder from the multilingual E5 family.

    E5 models were trained with the prefixes "query: " and "passage: ";
    leaving them out measurably hurts retrieval quality, so they are
    added here in one place. Other model families get no prefix.
    """

    def __init__(self, model_name: str, batch_size: int = 16):
        self.name = model_name
        self._batch_size = batch_size
        self._model = None  # loaded on first use: importing torch is slow
        self._is_e5 = "e5" in model_name.lower()

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name)
        return self._model

    def _encode(self, texts: Sequence[str], prefix: str, progress: bool) -> np.ndarray:
        inputs = [prefix + t for t in texts] if self._is_e5 else list(texts)
        vectors = self._load().encode(
            inputs,
            batch_size=self._batch_size,
            normalize_embeddings=True,  # unit length => dot product = cosine
            show_progress_bar=progress,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "query: ", progress=False)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "passage: ", progress=len(texts) > 50)


def fingerprint(model_name: str, texts: Sequence[str]) -> str:
    """Hash of the model name and all passage texts, to detect stale caches."""
    digest = hashlib.sha256(model_name.encode())
    for text in texts:
        digest.update(b"\x00" + text.encode("utf-8"))
    return digest.hexdigest()


class DenseIndex:
    """Matrix of passage embeddings with cosine-similarity search."""

    def __init__(self, matrix: np.ndarray):
        self.matrix = matrix.astype(np.float32)  # shape (n_passages, dim)

    @classmethod
    def build(cls, embedder: Embedder, texts: Sequence[str]) -> "DenseIndex":
        return cls(embedder.encode_passages(texts))

    @classmethod
    def load_or_build(
        cls, embedder: Embedder, texts: Sequence[str], matrix_path: Path, meta_path: Path
    ) -> "DenseIndex":
        """Load cached embeddings if they match, otherwise compute and save."""
        want = fingerprint(embedder.name, texts)
        if matrix_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == want:
                return cls(np.load(matrix_path))
        index = cls.build(embedder, texts)
        matrix_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(matrix_path, index.matrix)
        meta_path.write_text(
            json.dumps({"model": embedder.name, "fingerprint": want}), encoding="utf-8"
        )
        return index

    def search(
        self, query_vector: np.ndarray, top_k: int, mask: np.ndarray | None = None
    ) -> list[tuple[int, float]]:
        """Return up to ``top_k`` (doc_id, cosine similarity), best first."""
        scores = self.matrix @ query_vector
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i])]
