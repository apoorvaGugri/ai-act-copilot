"""Run the evaluation: three systems x 30 labelled cases.

Usage:
    python scripts/run_eval.py                       # everything still missing
    python scripts/run_eval.py --systems agent       # one system only
    python scripts/run_eval.py --cases spam-filter fraud-detection
    python scripts/run_eval.py --limit 5             # first 5 cases (quick try)

The run resumes where it stopped: finished (system, case) pairs are saved
in data/eval/runs/<model>/ and skipped next time. When the free tier's
daily token limit is reached it stops cleanly; run the same command the
next day. Then build the table with:  python scripts/report_eval.py
"""

from __future__ import annotations

import argparse
import logging
import sys

from copilot.agent.llm import OpenAICompatibleClient
from copilot.config import get_settings
from copilot.eval.runner import RUNS_DIR, load_cases, model_slug, run_all
from copilot.eval.systems import SYSTEMS, SystemRunner
from copilot.retrieval.hybrid import HybridRetriever

# Rough tokens per run, for the up-front estimate only.
TOKENS_PER_RUN = {"llm_only": 1_500, "simple_rag": 4_000, "agent": 9_600}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("    (%(message)s)"))
    logging.getLogger("copilot").addHandler(handler)
    logging.getLogger("copilot").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument("--cases", nargs="+", help="case ids (default: all)")
    parser.add_argument("--limit", type=int, help="only the first N cases")
    parser.add_argument("--force", action="store_true", help="re-run saved pairs")
    args = parser.parse_args()

    settings = get_settings()
    cases = load_cases()
    if args.cases:
        cases = [c for c in cases if c.id in args.cases]
    if args.limit:
        cases = cases[: args.limit]
    runs_dir = RUNS_DIR / model_slug(settings.llm_model)

    estimate = sum(TOKENS_PER_RUN[s] for s in args.systems) * len(cases)
    print(f"Model: {settings.llm_model}   Cases: {len(cases)}   Systems: {', '.join(args.systems)}")
    print(f"Estimated tokens if nothing is saved yet: ~{estimate:,} "
          f"(Groq free tier: ~200,000 per day)\n")  # fmt: skip

    llm = OpenAICompatibleClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        reasoning_effort=settings.llm_reasoning_effort,
    )
    runner = SystemRunner(HybridRetriever.from_disk(settings), llm)
    done = run_all(runner, cases, args.systems, runs_dir, settings.llm_model, force=args.force)

    used = llm.usage["prompt_tokens"] + llm.usage["completion_tokens"]
    print(f"\nTokens used in this session: {used:,}")
    if done:
        print("All runs saved. Next: python scripts/report_eval.py")


if __name__ == "__main__":
    main()
