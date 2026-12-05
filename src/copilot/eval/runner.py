"""Run the systems over the cases and save one JSON file per (system, case).

Results are written as they come in:

    data/eval/runs/<model>/<system>/<case-id>.json

so the run can stop at any time (Ctrl+C, daily token limit) and continue
later: finished pairs are skipped, unless they were produced by an older
version of the system (see SYSTEM_VERSIONS). The saved files are also the raw
evidence behind the results table, so they are kept in git.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable, Sequence

from copilot.agent.llm import LLMError, RateLimitError
from copilot.config import ROOT
from copilot.eval.metrics import Case
from copilot.eval.systems import SYSTEM_VERSIONS, SystemName, SystemRunner

CASES_PATH = ROOT / "data" / "eval" / "cases.json"
RUNS_DIR = ROOT / "data" / "eval" / "runs"


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    return [Case.model_validate(c) for c in json.loads(path.read_text(encoding="utf-8"))]


def model_slug(model: str) -> str:
    """'openai/gpt-oss-120b' -> 'openai_gpt-oss-120b' (safe as a folder name)."""
    return re.sub(r"[^\w.-]+", "_", model)


def run_path(runs_dir: Path, system: str, case_id: str) -> Path:
    return runs_dir / system / f"{case_id}.json"


def is_current(path: Path, system: str) -> bool:
    """Saved and produced by the current version of the system?"""
    if not path.exists():
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    return record.get("version", 1) == SYSTEM_VERSIONS.get(system, 1)


def run_all(
    runner: SystemRunner,
    cases: Sequence[Case],
    systems: Sequence[SystemName],
    runs_dir: Path,
    model: str,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> bool:
    """Run every missing (case, system) pair.

    Case-major order: all systems on case 1, then case 2, ... so a partial
    run still compares the systems on the same cases.

    Returns:
        True if everything is done, False if stopped by the rate limit.
    """
    todo = [
        (case, system)
        for case in cases
        for system in systems
        if force or not is_current(run_path(runs_dir, system, case.id), system)
    ]
    log(f"{len(todo)} runs to do ({len(cases) * len(systems) - len(todo)} already saved).")
    usage = getattr(runner.llm, "usage", {"prompt_tokens": 0, "completion_tokens": 0})

    for i, (case, system) in enumerate(todo, start=1):
        tokens_before = usage["prompt_tokens"] + usage["completion_tokens"]
        start = time.perf_counter()
        try:
            prediction = runner.predict(system, case.description, case.lang)
        except RateLimitError as err:
            log(f"\nStopped: {err}\nProgress is saved. Run the same command again later to continue.")
            return False
        except LLMError as err:
            # Not saved, so the next run retries this pair.
            log(f"[{i}/{len(todo)}] {case.id:<26} {system:<10} ERROR {err}")
            continue

        seconds = time.perf_counter() - start
        tokens = usage["prompt_tokens"] + usage["completion_tokens"] - tokens_before
        record = {
            "case_id": case.id,
            "system": system,
            "model": model,
            "version": SYSTEM_VERSIONS.get(system, 1),
            "seconds": round(seconds, 1),
            "tokens": tokens,
            "prediction": prediction.model_dump(),
        }
        path = run_path(runs_dir, system, case.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

        mark = "ok " if prediction.tier == case.tier else "XX "
        log(
            f"[{i}/{len(todo)}] {case.id:<26} {system:<10} {mark} "
            f"{prediction.tier} (expected {case.tier})  {seconds:.0f}s  {tokens:,} tok"
        )
    return True
