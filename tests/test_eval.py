"""Evaluation tests: case file, metrics on the real Act, runner resume/stop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from copilot.agent.llm import RateLimitError
from copilot.agent.schemas import EvidenceDraft
from copilot.eval.metrics import (
    CorpusLookup,
    check_citation,
    cites_expected,
    markdown_table,
    score_case,
    summarise,
)
from copilot.eval.runner import load_cases, run_all, run_path
from copilot.eval.systems import SystemRunner
from copilot.ingest.parser import parse_file
from copilot.retrieval.dense import DenseIndex
from copilot.retrieval.hybrid import HybridRetriever

ACT_TEXT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ai_act_en.txt"
pytestmark = pytest.mark.skipif(not ACT_TEXT.exists(), reason="bundled Act text missing")


@pytest.fixture(scope="module")
def chunks() -> list:
    return parse_file(ACT_TEXT)


@pytest.fixture(scope="module")
def lookup(chunks: list) -> CorpusLookup:
    return CorpusLookup(chunks)


def test_cases_file(lookup: CorpusLookup) -> None:
    cases = load_cases()
    assert len(cases) == 30
    assert len({c.id for c in cases}) == 30
    assert {c.tier for c in cases} == {"prohibited", "high_risk", "limited_risk", "minimal_risk"}
    assert sum(c.lang == "de" for c in cases) >= 6 and sum(c.hard for c in cases) >= 8
    # Every labelled citation must exist in the Act.
    assert [e for c in cases for e in c.citations if not lookup.find(e)] == []


def test_check_citation(lookup: CorpusLookup) -> None:
    good = EvidenceDraft(citation="Annex III, point 5(b)", quote="evaluate the creditworthiness of natural persons")
    wrong = EvidenceDraft(citation="Annex III(5)", quote="credit scoring is always prohibited")
    fake = EvidenceDraft(citation="Article 142(3)", quote="anything at all here")
    assert check_citation(good, lookup) == "grounded"  # point (b) resolves to Annex III(5)
    assert check_citation(wrong, lookup) == "wrong_quote"
    assert check_citation(fake, lookup) == "nonexistent"


def test_cites_expected() -> None:
    cited = [EvidenceDraft(citation="Annex III(4)(a)", quote="")]
    assert cites_expected(cited, ["Annex III(4)"])
    assert not cites_expected(cited, ["Annex III(5)"])
    assert not cites_expected([EvidenceDraft(citation="Annex III", quote="")], ["Annex III(4)"])


def test_score_and_table(lookup: CorpusLookup) -> None:
    case = load_cases()[0]  # hr-cv-deployer
    record = {
        "tokens": 1000,
        "seconds": 2.0,
        "prediction": {
            "tier": "high_risk",
            "role": "deployer",
            "citations": [
                {"citation": "Annex III(4)", "quote": "to analyse and filter job applications"},
                {"citation": "Article 6(9)", "quote": "made up paragraph"},
            ],
        },
    }
    score = score_case(case, "llm_only", record, lookup)
    assert score.tier_ok and score.role_ok and score.cites_expected
    assert (score.n_citations, score.n_ungrounded) == (2, 1)
    summary = summarise("llm_only", [score])
    assert summary.hallucination_rate == 0.5
    assert "| LLM only | 1 | 100% |" in markdown_table([summary])


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
class ZeroEmbedder:
    name = "zero"

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return np.zeros((len(texts), 2), dtype=np.float32)

    encode_passages = encode_queries


class BaselineLLM:
    """Answers the baseline prompt; raises the daily limit after ``budget`` calls."""

    def __init__(self, budget: int = 100):
        self.budget = budget
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def chat(self, messages: list[dict[str, str]]) -> str:
        if self.budget == 0:
            raise RateLimitError("tokens per day (TPD)")
        self.budget -= 1
        self.usage["prompt_tokens"] += 100
        return json.dumps({"tier": "high_risk", "role": "deployer", "reasoning": "r",
                           "citations": [{"citation": "Annex III(4)", "quote": "to analyse and filter job applications"}]})  # fmt: skip


def test_runner_saves_resumes_and_stops(chunks: list, tmp_path: Path) -> None:
    retriever = HybridRetriever(
        chunks, ZeroEmbedder(), DenseIndex(np.zeros((len(chunks), 2), np.float32)), None
    )
    cases = load_cases()[:3]
    logs: list[str] = []

    # Budget for two calls: the third raises the daily limit -> clean stop.
    runner = SystemRunner(retriever, BaselineLLM(budget=2))
    assert not run_all(runner, cases, ["llm_only", "simple_rag"], tmp_path, "m", log=logs.append)
    assert run_path(tmp_path, "llm_only", cases[0].id).exists()
    assert run_path(tmp_path, "simple_rag", cases[0].id).exists()
    assert not run_path(tmp_path, "llm_only", cases[1].id).exists()
    assert any("Stopped" in line for line in logs)

    # Next day: only the four missing pairs run.
    runner = SystemRunner(retriever, BaselineLLM())
    assert run_all(runner, cases, ["llm_only", "simple_rag"], tmp_path, "m", log=logs.append)
    assert "4 runs to do (2 already saved)." in logs
    record = json.loads(run_path(tmp_path, "simple_rag", cases[2].id).read_text("utf-8"))
    assert record["tokens"] == 100 and record["prediction"]["tier"] == "high_risk"


def test_outdated_version_is_rerun(chunks: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from copilot.eval import runner as runner_module

    retriever = HybridRetriever(
        chunks, ZeroEmbedder(), DenseIndex(np.zeros((len(chunks), 2), np.float32)), None
    )
    case = load_cases()[:1]
    logs: list[str] = []
    run_all(SystemRunner(retriever, BaselineLLM()), case, ["llm_only"], tmp_path, "m", log=logs.append)
    assert runner_module.is_current(run_path(tmp_path, "llm_only", case[0].id), "llm_only")

    monkeypatch.setitem(runner_module.SYSTEM_VERSIONS, "llm_only", 99)  # the system changed
    run_all(SystemRunner(retriever, BaselineLLM()), case, ["llm_only"], tmp_path, "m", log=logs.append)
    assert logs[-2] == "1 runs to do (0 already saved)."
