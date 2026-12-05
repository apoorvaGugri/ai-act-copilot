"""Second-stage ranking with a cross-encoder.

A bi-encoder embeds query and passage separately, which is fast but
coarse. A cross-encoder reads the query and one passage *together* and
outputs a relevance score: much more accurate, but too slow to run over
the whole corpus. So it only re-orders the ~20 candidates that BM25 and
the embeddings agreed on.
"""

from __future__ import annotations

from typing import Protocol, Sequence


class Reranker(Protocol):
    """Anything that scores (query, passage) pairs; higher = more relevant."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Sentence-transformers cross-encoder (multilingual by default)."""

    def __init__(self, model_name: str, batch_size: int = 8):
        self.name = model_name
        self._batch_size = batch_size
        self._model = None  # loaded on first use

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            # 512 tokens is the limit of the underlying model.
            self._model = CrossEncoder(self.name, max_length=512)
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, passage) for passage in passages]
        scores = self._load().predict(
            pairs, batch_size=self._batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]
