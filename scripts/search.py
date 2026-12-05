"""Query the index from the command line.

Usage:
    python scripts/search.py "CV screening tool that ranks job applicants"
    python scripts/search.py "Chatbot für Kundenservice" --k 3
    python scripts/search.py "emotion recognition at work" --kind article annex
    python scripts/search.py "social scoring" --no-rerank
    python scripts/search.py "social scoring" --rerank replace
    python scripts/search.py --cite "Article 6(3)"        # exact lookup

Each result shows where it ranked in BM25 and in the dense list, so you
can see which retriever found it.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time

from copilot.retrieval.hybrid import HybridRetriever


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("query", nargs="?", help="question in English or German")
    parser.add_argument("--k", type=int, default=5, help="number of results")
    parser.add_argument("--kind", nargs="+", choices=["recital", "article", "annex"])
    parser.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder")
    parser.add_argument(
        "--rerank", choices=["fuse", "replace"], help="reranker mode (default: settings)"
    )
    parser.add_argument("--cite", help="look up a provision instead of searching")
    args = parser.parse_args()

    retriever = HybridRetriever.from_disk(use_reranker=not args.no_rerank)

    if args.cite:
        for chunk in retriever.get(args.cite) or []:
            print(f"\n{chunk.header}  (p. {chunk.page_start})\n{chunk.text}")
        return
    if not args.query:
        parser.error("give a query or --cite")

    start = time.perf_counter()
    results = retriever.search(
        args.query,
        top_k=args.k,
        kinds=args.kind,
        rerank=False if args.no_rerank else (args.rerank or True),
    )
    elapsed = time.perf_counter() - start

    print(f"\nQuery: {args.query}   ({elapsed:.2f}s incl. model load)\n")
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        print(
            f"{rank}. {chunk.header}\n"
            f"   score={result.score:.4f}  bm25_rank={result.bm25_rank}  "
            f"dense_rank={result.dense_rank}  rerank_score={result.rerank_score}  "
            f"pages={chunk.page_start}-{chunk.page_end}"
        )
        preview = " ".join(chunk.text.split())[:320]
        print(textwrap.indent(textwrap.fill(preview, 96), "   "), "\n")


if __name__ == "__main__":
    main()
