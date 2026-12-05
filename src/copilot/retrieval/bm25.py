"""Sparse (keyword) retrieval: a small BM25 implementation on NumPy.

BM25 scores a passage by the query terms it contains, weighting rare terms
higher (IDF) and damping repeated terms and long passages. It is the
complement to embeddings: legal queries often hinge on exact tokens
("Annex III", "biometric", "deployer") that a dense model can blur.

The corpus is ~1,000 passages, so an inverted index in plain Python/NumPy
is instant and avoids another dependency.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Sequence

import numpy as np

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)  # runs of letters/digits, any language

# Function words carry no signal for ranking. English and German, because
# users may type German queries (those are mostly served by the dense side).
_STOPWORDS = frozenset(
    """
    a an and are as at be by for from in is it its of on or shall that the to
    which with this those these such any where not may been has have their
    der die das den dem des ein eine einer eines und oder ist sind wird werden
    für von mit auf im in zu zur zum bei als auch nicht dass
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case, split into words, drop stopwords, strip plural 's'.

    The plural rule is a deliberately tiny stemmer: it makes "systems"
    match "system" without pulling in a stemming library.
    """
    tokens: list[str] = []
    for token in _TOKEN.findall(text.lower()):
        if token in _STOPWORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


class BM25Index:
    """Okapi BM25 over a fixed list of documents."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75):
        """Build the inverted index.

        Args:
            documents: text of each passage (position = document id).
            k1: term-frequency saturation; higher = repeats count for more.
            b: length normalisation; 0 = none, 1 = full.
        """
        self.k1 = k1
        self.b = b
        self.n_docs = len(documents)

        tokenised = [tokenize(doc) for doc in documents]
        self._doc_len = np.array([len(t) for t in tokenised], dtype=np.float32)
        self._avg_len = float(self._doc_len.mean()) if self.n_docs else 0.0

        # term -> (ids of documents containing it, term frequency in each)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_id, tokens in enumerate(tokenised):
            for term, freq in Counter(tokens).items():
                postings[term].append((doc_id, freq))
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {
            term: (
                np.array([d for d, _ in entries], dtype=np.int64),
                np.array([f for _, f in entries], dtype=np.float32),
            )
            for term, entries in postings.items()
        }

    def _idf(self, doc_freq: int) -> float:
        """Inverse document frequency (Lucene variant, never negative)."""
        return math.log(1.0 + (self.n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for ``query`` (0 = no shared term)."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in set(tokenize(query)):
            if term not in self._postings:
                continue
            doc_ids, freqs = self._postings[term]
            norm = self.k1 * (1 - self.b + self.b * self._doc_len[doc_ids] / self._avg_len)
            scores[doc_ids] += self._idf(len(doc_ids)) * freqs * (self.k1 + 1) / (freqs + norm)
        return scores

    def search(
        self, query: str, top_k: int, mask: np.ndarray | None = None
    ) -> list[tuple[int, float]]:
        """Return up to ``top_k`` (doc_id, score) pairs, best first.

        Args:
            mask: optional boolean array; only documents where it is True
                are eligible (used for metadata filters).
        """
        scores = self.scores(query)
        if mask is not None:
            scores = np.where(mask, scores, 0.0)
        order = np.argsort(-scores, kind="stable")[:top_k]
        # Documents sharing no term with the query are not results at all.
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
