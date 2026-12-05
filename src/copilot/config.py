"""Central configuration: file paths, model names and retrieval defaults.

Everything tunable lives here so the rest of the code never hard-codes a
path or a model name. Each value can be overridden with an environment
variable (e.g. ``COPILOT_EMBED_MODEL=BAAI/bge-m3``), which is how the
Docker image and Hugging Face Space will be configured later.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path

def _find_root() -> Path:
    """Repo root: COPILOT_ROOT if set, else two levels above this file
    (editable install), else the working directory (e.g. a cloud host that
    installs the package normally and runs the app from the repo)."""
    if os.environ.get("COPILOT_ROOT"):
        return Path(os.environ["COPILOT_ROOT"])
    source_root = Path(__file__).resolve().parents[2]
    return source_root if (source_root / "data").is_dir() else Path.cwd()


ROOT = _find_root()

# The ML stack (sentence-transformers + PyTorch) is optional: without it the
# copilot runs in "light mode" (BM25 only, no reranker), which fits free
# hosting with ~1 GB of memory. Install it with: pip install -e ".[ml]"
ML_AVAILABLE = importlib.util.find_spec("sentence_transformers") is not None


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from a .env file into the environment.

    Real environment variables win over the file, so Docker / Hugging Face
    secrets override local settings. (Ten lines instead of a dependency.)
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    """Read ``COPILOT_<NAME>`` from the environment, else use the default."""
    return os.environ.get(f"COPILOT_{name}", default)


@dataclass(frozen=True)
class Settings:
    """Immutable settings object passed to the ingest and retrieval code."""

    # --- Files -----------------------------------------------------------
    raw_dir: Path = ROOT / "data" / "raw"
    processed_dir: Path = ROOT / "data" / "processed"

    # --- Models (all free, open weights, CPU-friendly) --------------------
    # Multilingual bi-encoder: German and English queries land in the same
    # vector space as the English legal text (needed for Stage 6).
    embed_model: str = field(
        default_factory=lambda: _env("EMBED_MODEL", "intfloat/multilingual-e5-small")
    )
    # Multilingual cross-encoder trained on mMARCO (incl. German).
    rerank_model: str = field(
        default_factory=lambda: _env(
            "RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
        )
    )

    # --- Language model (any OpenAI-compatible chat endpoint) -------------
    # Default: Groq's free tier serving an open-weight model. To switch
    # provider, change these three values in .env; no code changes needed.
    llm_base_url: str = field(
        default_factory=lambda: _env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    )
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "openai/gpt-oss-120b"))
    llm_api_key: str = field(
        default_factory=lambda: _env("LLM_API_KEY", os.environ.get("GROQ_API_KEY", ""))
    )
    # Reasoning models spend hidden "thinking" tokens; "low" keeps the agent
    # inside the free tier's tokens-per-minute limit. Empty = do not send.
    llm_reasoning_effort: str = field(
        default_factory=lambda: _env("LLM_REASONING_EFFORT", "low")
    )

    # --- Agent -------------------------------------------------------------
    # Extra passages found by hybrid search in each reasoning step, on top
    # of the provisions that the step always loads by citation.
    supplementary_k: int = field(default_factory=lambda: int(_env("SUPPLEMENTARY_K", "2")))

    # --- Chunking --------------------------------------------------------
    # Units longer than this are split further (by lettered point, then by
    # sentence window). ~300 words of legal English stays under the
    # 512-token limit of both models, so nothing is silently truncated.
    max_chunk_words: int = 300

    # --- Retrieval -------------------------------------------------------
    candidates_per_retriever: int = 30  # top-n taken from BM25 and from dense
    rerank_pool: int = 20  # fused candidates sent to the cross-encoder
    rrf_k: int = 60  # Reciprocal Rank Fusion constant (standard value)
    # How the cross-encoder is used. Measured with scripts/eval_retrieval.py
    # on 18 queries (Hit@5 / MRR): replace 0.67 / 0.53, fuse 0.56 / 0.43,
    # no reranker 0.44 / 0.40 - so "replace" is the default.
    #   "replace" - its score alone decides the final order
    #   "fuse"    - its ranking is a third vote next to BM25 and dense
    #   "off"     - no reranking
    rerank_mode: str = field(
        default_factory=lambda: _env("RERANK_MODE", "replace" if ML_AVAILABLE else "off")
    )
    # Dense (embedding) retrieval: "on", "off", or "auto" = on if the ML
    # stack is installed.
    dense_mode: str = field(default_factory=lambda: _env("DENSE", "auto"))

    @property
    def use_dense(self) -> bool:
        return self.dense_mode == "on" or (self.dense_mode == "auto" and ML_AVAILABLE)
    top_k: int = 5  # final results returned

    # --- Derived paths ---------------------------------------------------
    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def embeddings_path(self) -> Path:
        return self.processed_dir / "embeddings.npy"

    @property
    def embeddings_meta_path(self) -> Path:
        return self.processed_dir / "embeddings.meta.json"


def get_settings() -> Settings:
    """Factory used by scripts and (later) the API as a dependency."""
    return Settings()
