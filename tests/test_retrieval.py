"""Retrieval tests. Models are replaced by tiny fakes so the tests run offline."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from copilot.ingest.models import Chunk
from copilot.retrieval.bm25 import BM25Index, tokenize
from copilot.retrieval.dense import DenseIndex
from copilot.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion

# word -> vector dimension. "bewerber" (German: applicants) shares a dimension
# with "recruitment", imitating what a multilingual embedding model does.
WORD_TO_DIM = {"biometric": 0, "recruitment": 1, "bewerber": 1, "chatbot": 2, "toy": 3}


class FakeEmbedder:
    """Bag-of-words embedder over four concepts."""

    name = "fake"

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), 4), dtype=np.float32)
        for row, text in enumerate(texts):
            for word, dim in WORD_TO_DIM.items():
                if word in text.lower():
                    vectors[row, dim] = 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    encode_queries = _encode
    encode_passages = _encode


class FakeReranker:
    """Prefers passages that contain the word 'candidates'."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [1.0 if "candidates" in p else 0.0 for p in passages]


def make_chunk(citation: str, kind: str, text: str) -> Chunk:
    return Chunk(chunk_id=citation, citation=citation, kind=kind, number="1",
                 text=text, page_start=1, page_end=1)  # fmt: skip


CHUNKS = [
    make_chunk("Article 5(1)(g)", "article", "biometric categorisation systems are prohibited"),
    make_chunk("Annex III(4)", "annex", "recruitment or selection, to evaluate candidates"),
    make_chunk("Article 50(1)", "article", "chatbot users are informed they interact with AI"),
    make_chunk("Recital 48", "recital", "recruitment systems may affect career prospects"),
]


def make_retriever(reranker: FakeReranker | None = None) -> HybridRetriever:
    embedder = FakeEmbedder()
    dense = DenseIndex.build(embedder, [c.search_text for c in CHUNKS])
    return HybridRetriever(CHUNKS, embedder, dense, reranker)


def test_tokenize() -> None:
    assert tokenize("The AI systems of Annex III") == ["ai", "system", "annex", "iii"]


def test_bm25_ranks_matching_document_first() -> None:
    index = BM25Index(["biometric identification", "toys and lifts", "biometric data of toys"])
    hits = index.search("biometric identification", top_k=3)
    assert [doc for doc, _ in hits] == [0, 2]  # doc 1 shares no term -> excluded
    assert index.search("unknownword", top_k=3) == []


def test_bm25_mask() -> None:
    index = BM25Index(["biometric", "biometric"])
    assert [d for d, _ in index.search("biometric", 2, np.array([False, True]))] == [1]


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert [doc for doc, _ in fused][:2] == [1, 3]  # in both lists beats in one


def test_hybrid_search_and_filters() -> None:
    retriever = make_retriever()
    top = retriever.search("recruitment software", top_k=2)
    assert {r.chunk.citation for r in top} == {"Annex III(4)", "Recital 48"}
    assert top[0].bm25_rank is not None and top[0].dense_rank is not None
    only_annex = retriever.search("recruitment software", kinds=["annex"])
    assert [r.chunk.citation for r in only_annex] == ["Annex III(4)"]


def test_dense_side_finds_german_query() -> None:
    # No English keyword overlap: BM25 returns nothing, embeddings still match.
    top = make_retriever().search("Bewerber", top_k=1)
    assert top[0].bm25_rank is None and top[0].dense_rank == 1
    assert "recruitment" in top[0].chunk.text


def test_reranker_modes() -> None:
    retriever = make_retriever(FakeReranker())
    for mode in ("fuse", "replace"):
        top = retriever.search("recruitment software", top_k=1, rerank=mode)
        assert top[0].chunk.citation == "Annex III(4)" and top[0].rerank_score == 1.0
    assert retriever.search("recruitment software", rerank=False)[0].rerank_score is None


def test_fuse_keeps_first_stage_winner_when_reranker_disagrees() -> None:
    class Contrarian:
        """Scores the chatbot passage highest whatever the query is."""

        def score(self, query: str, passages: Sequence[str]) -> list[float]:
            return [1.0 if "chatbot" in p else 0.0 for p in passages]

    retriever = make_retriever(Contrarian())
    query = "biometric chatbot biometric"  # both retrievers rank Article 5(1)(g) first
    assert retriever.search(query, rerank="replace")[0].chunk.citation == "Article 50(1)"
    assert retriever.search(query, rerank="fuse")[0].chunk.citation == "Article 5(1)(g)"


def test_single_retriever_baselines() -> None:
    retriever = make_retriever()
    assert retriever.search("Bewerber", retrievers=["bm25"]) == []
    assert retriever.search("Bewerber", retrievers=["dense"])[0].dense_rank == 1


def test_get_by_citation() -> None:
    retriever = make_retriever()
    assert retriever.get("article 50 (1)")[0].citation == "Article 50(1)"
    assert [c.citation for c in retriever.get("Article 5")] == ["Article 5(1)(g)"]
    assert retriever.get("Article 99") == []


def test_light_mode_without_dense(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Light mode loads only the chunks: no embeddings, no ML stack."""
    from copilot.config import Settings
    from copilot.ingest.models import save_chunks

    settings = Settings(processed_dir=tmp_path, dense_mode="off", rerank_mode="off")
    save_chunks(CHUNKS, settings.chunks_path)
    retriever = HybridRetriever.from_disk(settings)
    top = retriever.search("recruitment software", top_k=2)
    assert top and all(r.dense_rank is None for r in top)
    assert not settings.embeddings_path.exists()  # nothing was embedded
