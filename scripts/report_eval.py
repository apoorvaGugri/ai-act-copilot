"""Build the results table from the saved evaluation runs.

Usage:
    python scripts/report_eval.py               # table + per-case errors
    python scripts/report_eval.py --all-cases   # also cases where a system was saved but others not

Only cases finished by every system are compared (so a half-finished run
still gives a fair table). Writes:

    data/eval/results.md         the table and the metric definitions
    data/eval/results_cases.csv  one row per (system, case)
    README.md                    the table, between the RESULTS markers
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict

from copilot.config import ROOT, get_settings
from copilot.eval.metrics import CorpusLookup, markdown_table, score_case, summarise
from copilot.eval.runner import RUNS_DIR, is_current, load_cases, model_slug, run_path
from copilot.eval.systems import SYSTEMS
from copilot.ingest.models import load_chunks

RESULTS_MD = ROOT / "data" / "eval" / "results.md"
README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
RESULTS_CSV = ROOT / "data" / "eval" / "results_cases.csv"

DEFINITIONS = """\
- **Tier accuracy**: predicted risk tier equals the label. *Hard cases* are the
  edge cases (exceptions, two tiers at once, roles other than provider/deployer).
- **Role accuracy**: predicted role (provider, deployer, importer, distributor) equals the label.
- **Citation correctness**: share of cases where the system cites the provision that
  decides the case (e.g. Annex III(4) for CV screening).
- **Hallucination rate**: share of the citations shown to the user that are not grounded
  in the Act: the provision does not exist, or the quote is not in it. All systems are
  checked by the same code against the full text. For the agent, the rate before its
  verifier ran is shown too."""


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--all-cases", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    runs_dir = RUNS_DIR / model_slug(settings.llm_model)
    lookup = CorpusLookup(load_chunks(settings.chunks_path))
    cases = load_cases()

    def saved(system: str, case_id: str) -> bool:
        """Saved by the current version of the system (older runs are ignored)."""
        return is_current(run_path(runs_dir, system, case_id), system)

    systems = [s for s in SYSTEMS if any(saved(s, c.id) for c in cases)]
    if not systems:
        sys.exit(f"No saved runs in {runs_dir}. Run: python scripts/run_eval.py")
    if not args.all_cases:
        cases = [c for c in cases if all(saved(s, c.id) for s in systems)]

    scores = {
        system: [
            score_case(c, system, json.loads(run_path(runs_dir, system, c.id).read_text("utf-8")), lookup)
            for c in cases
            if saved(system, c.id)
        ]
        for system in systems
    }
    table = markdown_table([summarise(s, scores[s]) for s in systems])

    print(f"\nModel: {settings.llm_model}   Cases compared: {len(cases)}\n")
    print(table)
    print("\nWrong tiers:")
    for system in systems:
        for s in scores[system]:
            if not s.tier_ok:
                print(f"  {system:<10} {s.case_id:<26} predicted {s.predicted_tier}, expected {s.expected_tier}")

    RESULTS_MD.write_text(
        f"# Evaluation results\n\nModel: `{settings.llm_model}` (temperature 0), "
        f"{len(cases)} labelled cases.\n\n{table}\n\n{DEFINITIONS}\n",
        encoding="utf-8",
    )
    # Keep the README in sync: replace the block between the two markers.
    readme = README.read_text(encoding="utf-8") if README.exists() else ""
    if START in readme and END in readme:
        before, rest = readme.split(START, 1)
        after = rest.split(END, 1)[1]
        block = f"\n{len(cases)} cases, model `{settings.llm_model}`.\n\n{table}\n"
        README.write_text(before + START + block + END + after, encoding="utf-8")
        print(f"Updated: {README}")

    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as fh:
        rows = [asdict(s) for system in systems for s in scores[system]]
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {RESULTS_MD}\nSaved: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
