"""Classify an AI system from the command line.

Usage:
    python scripts/classify.py "We use a tool that ranks job applicants' CVs."
    python scripts/classify.py "Ein Chatbot beantwortet Kundenanfragen." --lang de
    python scripts/classify.py "..." --assume            # never ask follow-ups
    python scripts/classify.py "..." --json result.json  # save the full output

If key facts are missing the agent asks follow-up questions; type the
answers and it continues.
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap
import time
from pathlib import Path

from copilot.agent.graph import Copilot
from copilot.agent.llm import LLMError
from copilot.agent.schemas import AgentResult
from copilot.i18n import t

STATUS_MARK = {
    "verified": "ok",
    "quote_mismatch": "FLAG",
    "not_in_context": "REMOVED",
    "unknown_citation": "REMOVED",
}


def wrap(text: str, indent: str = "    ") -> str:
    return textwrap.fill(" ".join(text.split()), 96, initial_indent=indent, subsequent_indent=indent)


def show(result: AgentResult) -> None:
    lang = result.language
    print("\n" + "=" * 70)
    print(f"Risk tier:   {t('tier.' + str(result.tier), lang)}")
    print(f"Confidence:  {result.confidence:.2f}")
    print(f"Your role:   {t('role.' + result.role, lang) if result.role else '?'}")
    print("=" * 70)

    print("\nREASONING TRACE")
    for step in result.trace:
        answer = t("answer." + step.applies, lang).upper()
        if step.step == "role":
            answer = t(f"role.{result.role}", lang) if result.role else t("answer.unclear", lang)
        print(f"\n  {t('step.' + step.step, lang)}: {answer} ({t('conf.' + step.confidence, lang)})")
        print(wrap(step.reasoning))
        for e in step.evidence + step.rejected:
            print(f"    [{STATUS_MARK[e.status]}] {e.citation}: \"{e.quote[:90]}\"")
        for note in step.notes:
            print(f"    note: {note}")

    print("\nCHECKLIST (applies to you)")
    for item in result.obligations:
        if item.applies_to_you:
            print(f"  [ ] {item.text}  ({item.citation})")
    others = [o for o in result.obligations if not o.applies_to_you]
    if others:
        print(f"  ... plus {len(others)} obligations for other roles (see --json)")

    print("\nWARNINGS")
    for warning in result.warnings:
        print(wrap(warning, "  - "))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    # Show our own rate-limit waits so a pause does not look like a hang.
    # The handler sits on the "copilot" logger only, so messages from other
    # libraries (e.g. Hugging Face) are not printed a second time.
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("  (%(message)s)"))
    logging.getLogger("copilot").addHandler(handler)
    logging.getLogger("copilot").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("description", help="the AI system, in English or German")
    parser.add_argument("--lang", choices=["en", "de"], default="en")
    parser.add_argument("--assume", action="store_true", help="do not ask follow-up questions")
    parser.add_argument("--json", type=Path, help="write the full result to this file")
    args = parser.parse_args()

    try:
        copilot = Copilot.from_settings()
        start = time.perf_counter()
        result = copilot.run(args.description, args.lang, allow_assumptions=args.assume)
        if result.status == "needs_clarification":
            print("\nA few facts are missing. Press Enter to skip a question.\n")
            answers = {q: input(f"  {q}\n  > ") for q in result.questions}
            result = copilot.run(args.description, args.lang, answers=answers)
        elapsed = time.perf_counter() - start
    except LLMError as err:
        sys.exit(f"\nLLM error: {err}")

    show(result)
    usage = getattr(copilot.llm, "usage", {})
    print(f"\n{elapsed:.0f}s, {usage.get('calls', '?')} LLM calls, "
          f"{usage.get('prompt_tokens', 0) + usage.get('completion_tokens', 0)} tokens")  # fmt: skip
    if args.json:
        args.json.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved: {args.json}")


if __name__ == "__main__":
    main()
