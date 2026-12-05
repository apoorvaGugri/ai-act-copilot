"""Compare retrieval configurations on a small labelled query set.

Usage:
    python scripts/eval_retrieval.py            # summary table
    python scripts/eval_retrieval.py --details  # plus the top hits per query

For every query in data/eval/retrieval_queries.json we know which
provision should come back. Each configuration is scored with:

    Hit@5   share of queries with an expected provision in the top 5
    MRR     mean of 1 / rank of the first expected provision (0 if absent
            from the top 10); rewards putting it near the top

Search is restricted to articles and annexes, because those are the
operative provisions the agent classifies with (recitals only explain).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from copilot.config import ROOT
from copilot.retrieval.hybrid import HybridRetriever, SearchResult

QUERIES_PATH = ROOT / "data" / "eval" / "retrieval_queries.json"
DEPTH = 10  # how far down the ranking we look

# name -> keyword arguments for HybridRetriever.search
CONFIGS: dict[str, dict[str, Any]] = {
    "BM25 only": {"retrievers": ["bm25"], "rerank": False},
    "Dense only": {"retrievers": ["dense"], "rerank": False},
    "Hybrid (RRF)": {"rerank": False},
    "Hybrid + rerank (replace)": {"rerank": "replace"},
    "Hybrid + rerank (fuse)": {"rerank": "fuse"},
}


def first_hit_rank(results: list[SearchResult], expected: list[str]) -> int | None:
    """1-based rank of the first result matching an expected citation.

    "Article 53" matches any of its paragraphs ("Article 53(1)", ...).
    """
    for rank, result in enumerate(results, start=1):
        citation = result.chunk.citation
        if any(citation == e or citation.startswith(e + "(") for e in expected):
            return rank
    return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--details", action="store_true", help="show hits per query")
    args = parser.parse_args()

    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    retriever = HybridRetriever.from_disk()
    langs = sorted({q["lang"] for q in queries})

    # ranks[config][i] = rank of the first correct hit for query i (or None)
    ranks: dict[str, list[int | None]] = {name: [] for name in CONFIGS}
    for q in queries:
        if args.details:
            print(f"\n[{q['lang']}] {q['query']}   expected: {q['expected']}")
        for name, kwargs in CONFIGS.items():
            results = retriever.search(
                q["query"], top_k=DEPTH, kinds=["article", "annex"], **kwargs
            )
            rank = first_hit_rank(results, q["expected"])
            ranks[name].append(rank)
            if args.details:
                top = ", ".join(r.chunk.chunk_id for r in results[:5])
                print(f"   {name:<26} rank={rank!s:<5} top5: {top}")

    def metrics(name: str, lang: str | None) -> tuple[float, float]:
        chosen = [
            r for r, q in zip(ranks[name], queries) if lang is None or q["lang"] == lang
        ]
        hit = sum(r is not None and r <= 5 for r in chosen) / len(chosen)
        mrr = sum(1 / r for r in chosen if r is not None) / len(chosen)
        return hit, mrr

    # Markdown table, ready to paste into the README.
    groups: list[str | None] = [None, *langs]
    header = "| Configuration |" + "".join(
        f" Hit@5 {g or 'all'} | MRR {g or 'all'} |" for g in groups
    )
    print(f"\n{len(queries)} queries, articles and annexes only\n")
    print(header)
    print("|---|" + "---:|---:|" * len(groups))
    for name in CONFIGS:
        cells = "".join(
            f" {hit:.2f} | {mrr:.2f} |" for hit, mrr in (metrics(name, g) for g in groups)
        )
        print(f"| {name} |{cells}")


if __name__ == "__main__":
    main()
