"""Build the search index: parse the Act into chunks, then embed them.

Usage:
    python scripts/build_index.py                  # auto-detect the source
    python scripts/build_index.py --source data/raw/TA-9-2024-0138_EN.pdf
    python scripts/build_index.py --skip-embeddings   # parse only (fast)

Source selection (when --source is not given):
    1. the first PDF in data/raw/, if it parses into the expected
       180 recitals / 113 articles / 13 annexes;
    2. otherwise the bundled text extraction data/raw/ai_act_en.txt.

Outputs (in data/processed/):
    chunks.jsonl          one chunk per line, with metadata
    embeddings.npy        passage embedding matrix
    embeddings.meta.json  model name + fingerprint for cache invalidation
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from copilot.config import get_settings
from copilot.ingest.models import Chunk, save_chunks
from copilot.ingest.parser import parse_file, validate

FALLBACK_NAME = "ai_act_en.txt"


def parse_with_fallback(raw_dir: Path, max_words: int) -> tuple[list[Chunk], Path]:
    """Try each PDF in ``raw_dir``; fall back to the bundled text file."""
    candidates = sorted(raw_dir.glob("*.pdf")) + [raw_dir / FALLBACK_NAME]
    for path in candidates:
        if not path.exists():
            continue
        try:
            chunks = parse_file(path, max_words=max_words)
        except Exception as exc:  # noqa: BLE001 - report and try the next source
            print(f"[warn] {path.name}: could not be parsed ({exc})")
            continue
        problems = validate(chunks)
        if not problems:
            return chunks, path
        print(f"[warn] {path.name}: parse looks wrong ({'; '.join(problems)})")
    sys.exit(f"No usable source found in {raw_dir}. Put the AI Act PDF there.")


def main() -> None:
    # Legal text contains quotes like ‘ ’ that the Windows console may reject.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, help="PDF or .txt of the AI Act")
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()
    settings = get_settings()

    # 1) Parse ------------------------------------------------------------
    if args.source:
        chunks, source = parse_file(args.source, settings.max_chunk_words), args.source
        for problem in validate(chunks):
            print(f"[warn] {problem}")
    else:
        chunks, source = parse_with_fallback(settings.raw_dir, settings.max_chunk_words)
    save_chunks(chunks, settings.chunks_path)

    kinds = Counter(c.kind for c in chunks)
    words = sorted(c.n_words for c in chunks)
    print(f"Source:  {source.name}")
    print(f"Chunks:  {len(chunks)}  {dict(kinds)}")
    print(f"Words:   median {words[len(words) // 2]}, max {words[-1]}")
    print(f"Saved:   {settings.chunks_path}")

    # 2) Embed ------------------------------------------------------------
    if args.skip_embeddings or not settings.use_dense:
        if not settings.use_dense:
            print("Light mode (sentence-transformers not installed): BM25 only, no embeddings.")
        return
    from copilot.retrieval.dense import DenseIndex, E5Embedder

    print(f"Embedding with {settings.embed_model} (first run downloads the model) ...")
    index = DenseIndex.load_or_build(
        E5Embedder(settings.embed_model),
        [c.search_text for c in chunks],
        settings.embeddings_path,
        settings.embeddings_meta_path,
    )
    print(f"Saved:   {settings.embeddings_path}  shape={index.matrix.shape}")


if __name__ == "__main__":
    main()
