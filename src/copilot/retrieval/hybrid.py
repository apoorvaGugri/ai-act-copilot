"""Hybrid retriever: BM25 + embeddings -> rank fusion -> cross-encoder.

Pipeline for one query:

    query ──► BM25 top-30 ─────┐
          └─► dense top-30 ────┴─► RRF fusion ─► top-20 ─► reranker ─► top-5

Reciprocal Rank Fusion (RRF) merges ranked lists using ranks only:
``score(d) = sum over lists of 1 / (k + rank_in_list)``. BM25 scores and
cosine similarities live on different scales, so comparing ranks avoids
having to normalise or weight them.

The reranker can be used in two ways (``Settings.rerank_mode``):
  * "fuse":    its ranking is added to the RRF sum as a third vote. A
               passage that BM25 and the embeddings both put first stays
               near the top even if the reranker disagrees.
  * "replace": its score alone decides the order (the textbook setup).
               Best when the reranker is strong on the domain; a small
               general-purpose model on legal text often is not.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, Literal, Sequence

import numpy as np
from pydantic import BaseModel

from copilot.config import Settings, get_settings
from copilot.ingest.models import Chunk, ChunkKind, load_chunks
from copilot.retrieval.bm25 import BM25Index
from copilot.retrieval.dense import DenseIndex, E5Embedder, Embedder
from copilot.retrieval.reranker import CrossEncoderReranker, Reranker


RerankMode = Literal["fuse", "replace", "off"]
RetrieverName = Literal["bm25", "dense"]


class SearchResult(BaseModel):
    """A retrieved chunk with the evidence for why it was ranked there."""

    chunk: Chunk
    score: float  # final ranking score (meaning depends on the rerank mode)
    rrf_score: float  # fusion of the BM25 and dense ranks
    bm25_rank: int | None = None  # 1-based rank in the BM25 list, if present
    dense_rank: int | None = None  # 1-based rank in the dense list, if present
    rerank_score: float | None = None


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[int]], k: int = 60
) -> list[tuple[int, float]]:
    """Fuse ranked lists of document ids into one list, best first."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def normalise_citation(citation: str) -> str:
    """Canonical form for lookups: 'article 6 (3)' -> 'article 6(3)'."""
    text = re.sub(r"\s+", " ", citation.strip().lower())
    return re.sub(r"\s*\(\s*", "(", text).replace(" )", ")")


class HybridRetriever:
    """Search over the chunks of the AI Act."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder | None,
        dense: DenseIndex | None,
        reranker: Reranker | None = None,
        settings: Settings | None = None,
    ):
        self.chunks = list(chunks)
        self.settings = settings or get_settings()
        self._embedder = embedder
        self._dense = dense
        self._reranker = reranker
        self._bm25 = BM25Index([c.search_text for c in self.chunks])
        # citation -> chunks (several if a unit was cut into windows)
        self._by_citation: dict[str, list[Chunk]] = {}
        for chunk in self.chunks:
            self._by_citation.setdefault(normalise_citation(chunk.citation), []).append(chunk)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_disk(
        cls, settings: Settings | None = None, use_reranker: bool = True
    ) -> "HybridRetriever":
        """Load chunks and (cached) embeddings produced by build_index.py."""
        settings = settings or get_settings()
        if not settings.chunks_path.exists():
            raise FileNotFoundError(
                f"{settings.chunks_path} not found. Run: python scripts/build_index.py"
            )
        chunks = load_chunks(settings.chunks_path)
        if not settings.use_dense:  # light mode: BM25 only, no ML stack needed
            reranker = CrossEncoderReranker(settings.rerank_model) if use_reranker else None
            return cls(chunks, None, None, reranker, settings)
        embedder = E5Embedder(settings.embed_model)
        dense = DenseIndex.load_or_build(
            embedder,
            [c.search_text for c in chunks],
            settings.embeddings_path,
            settings.embeddings_meta_path,
        )
        reranker = CrossEncoderReranker(settings.rerank_model) if use_reranker else None
        return cls(chunks, embedder, dense, reranker, settings)

    # ------------------------------------------------------------------
    # Lookup by citation (used by the Stage 2 citation verifier)
    # ------------------------------------------------------------------
    def get(self, citation: str) -> list[Chunk]:
        """Exact lookup, e.g. 'Article 6(3)'.

        A citation of a whole unit also returns its parts: 'Article 6'
        returns every paragraph of Article 6, 'Annex III' every area.
        """
        key = normalise_citation(citation)
        if key in self._by_citation:
            return self._by_citation[key]
        return [
            chunk
            for cit, group in self._by_citation.items()
            if cit.startswith(key + "(") or cit.startswith(key + " section")
            for chunk in group
        ]

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def _mask(
        self,
        kinds: Sequence[ChunkKind] | None,
        where: Callable[[Chunk], bool] | None,
    ) -> np.ndarray | None:
        """Boolean array marking the chunks that pass the metadata filters."""
        if kinds is None and where is None:
            return None
        return np.array(
            [
                (kinds is None or c.kind in kinds) and (where is None or where(c))
                for c in self.chunks
            ],
            dtype=bool,
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        kinds: Sequence[ChunkKind] | None = None,
        where: Callable[[Chunk], bool] | None = None,
        rerank: bool | RerankMode = True,
        retrievers: Sequence[RetrieverName] = ("bm25", "dense"),
    ) -> list[SearchResult]:
        """Return the ``top_k`` most relevant chunks for ``query``.

        Args:
            query: natural-language question, in English or German.
            top_k: number of results (default from settings).
            kinds: restrict to e.g. ``["article", "annex"]``.
            where: arbitrary predicate, e.g. ``lambda c: c.number == "5"``
                to search inside Article 5 only.
            rerank: True = mode from settings, False = "off", or a mode
                name ("fuse" / "replace" / "off").
            retrievers: first-stage retrievers to use. Passing only one
                gives the BM25-only / dense-only baselines for evaluation.
        """
        cfg = self.settings
        top_k = top_k or cfg.top_k
        mask = self._mask(kinds, where)
        n = cfg.candidates_per_retriever
        mode: str = cfg.rerank_mode if rerank is True else (rerank or "off")
        if self._reranker is None:
            mode = "off"

        # 1) First stage: independent candidate lists.
        bm25_hits = self._bm25.search(query, n, mask) if "bm25" in retrievers else []
        dense_hits: list[tuple[int, float]] = []
        if "dense" in retrievers and self._dense is not None and self._embedder is not None:
            query_vector = self._embedder.encode_queries([query])[0]
            dense_hits = self._dense.search(query_vector, n, mask)
        bm25_rank = {doc: r for r, (doc, _) in enumerate(bm25_hits, start=1)}
        dense_rank = {doc: r for r, (doc, _) in enumerate(dense_hits, start=1)}

        # 2) Fuse by rank.
        fused = reciprocal_rank_fusion(
            [[d for d, _ in bm25_hits], [d for d, _ in dense_hits]], k=cfg.rrf_k
        )
        results = [
            SearchResult(
                chunk=self.chunks[doc],
                score=rrf,
                rrf_score=rrf,
                bm25_rank=bm25_rank.get(doc),
                dense_rank=dense_rank.get(doc),
            )
            for doc, rrf in fused
        ]

        # 3) Second stage: the cross-encoder scores the best candidates.
        if mode != "off" and results:
            assert self._reranker is not None
            pool = results[: cfg.rerank_pool]
            scores = self._reranker.score(query, [r.chunk.search_text for r in pool])
            for result, score in zip(pool, scores):
                result.rerank_score = score
            by_reranker = sorted(pool, key=lambda r: -(r.rerank_score or 0.0))
            for rank, result in enumerate(by_reranker, start=1):
                if mode == "replace":
                    result.score = result.rerank_score or 0.0
                else:  # "fuse": the reranker's rank is one more RRF vote
                    result.score = result.rrf_score + 1.0 / (cfg.rrf_k + rank)
            results = sorted(pool, key=lambda r: -r.score)

        return results[:top_k]
