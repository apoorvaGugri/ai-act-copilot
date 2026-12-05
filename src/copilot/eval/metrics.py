"""Scoring: tier accuracy, citation correctness and hallucination rate.

Definitions (also printed under the results table):

  Tier accuracy        share of cases where the predicted tier equals the label.
  Role accuracy        same for the role.
  Citation correctness share of cases (that have labelled citations) where the
                       system cites a decisive provision for that case, e.g.
                       "Annex III(4)" or one of its points.
  Hallucination rate   share of all citations shown to the user that are not
                       grounded: the provision does not exist, or the quote is
                       not found in it. Checked with the same string logic as
                       the agent's verifier, against the whole Act.

Every system is scored by the same code against the same text, so the
agent gets no advantage from having verified its own citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import mean
from typing import Iterable, Literal, Sequence

from pydantic import BaseModel

from copilot.agent.schemas import EvidenceDraft
from copilot.agent.verify import canonical, quote_in_text
from copilot.ingest.models import Chunk

CitationStatus = Literal["grounded", "wrong_quote", "nonexistent"]


class Case(BaseModel):
    """One labelled test case (see data/eval/cases.json)."""

    id: str
    lang: Literal["en", "de"]
    hard: bool
    description: str
    tier: str
    role: str
    citations: list[str]
    note: str = ""


class CorpusLookup:
    """Find the passages behind any citation, however it is written.

    'Annex III(5)(b)' is not a chunk of its own, so the lookup strips the
    last bracket until it finds one: 'Annex III(5)'. A citation of a whole
    unit ('Article 5') returns all its parts.
    """

    def __init__(self, chunks: Iterable[Chunk]):
        self._by_key: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            self._by_key.setdefault(canonical(chunk.citation), []).append(chunk)

    def find(self, citation: str) -> list[Chunk]:
        key = canonical(citation)
        while key:
            if key in self._by_key:
                return self._by_key[key]
            parts = [c for k, group in self._by_key.items() if k.startswith(key + "(") for c in group]
            if parts:
                return parts
            shorter = re.sub(r"\([^()]*\)$", "", key)
            if shorter == key:
                return []
            key = shorter
        return []


def check_citation(evidence: EvidenceDraft, lookup: CorpusLookup) -> CitationStatus:
    """Is this (citation, quote) pair supported by the Act's text?"""
    chunks = lookup.find(evidence.citation)
    if not chunks:
        return "nonexistent"
    if any(quote_in_text(evidence.quote, f"{c.context or ''} {c.text}") for c in chunks):
        return "grounded"
    return "wrong_quote"


def cites_expected(citations: Sequence[EvidenceDraft], expected: Sequence[str]) -> bool:
    """Does any citation name (a part of) one of the expected provisions?"""
    wanted = [canonical(e) for e in expected]
    for evidence in citations:
        cited = canonical(evidence.citation)
        if any(cited == w or cited.startswith(w + "(") for w in wanted):
            return True
    return False


@dataclass
class CaseScore:
    """Scores of one system on one case."""

    case_id: str
    system: str
    lang: str
    hard: bool
    tier_ok: bool
    role_ok: bool
    cites_expected: bool | None  # None if the case has no labelled citations
    n_citations: int
    n_ungrounded: int
    n_raw: int  # agent: before verification
    n_raw_ungrounded: int
    tokens: int
    seconds: float
    predicted_tier: str | None
    expected_tier: str


def score_case(case: Case, system: str, record: dict, lookup: CorpusLookup) -> CaseScore:
    """Score one saved run (see runner.py for the record format)."""
    prediction = record["prediction"]
    shown = [EvidenceDraft(**c) for c in prediction["citations"]]
    raw = [EvidenceDraft(**c) for c in prediction.get("raw_citations") or prediction["citations"]]
    ungrounded = lambda items: sum(check_citation(e, lookup) != "grounded" for e in items)  # noqa: E731
    return CaseScore(
        case_id=case.id,
        system=system,
        lang=case.lang,
        hard=case.hard,
        tier_ok=prediction["tier"] == case.tier,
        role_ok=prediction["role"] == case.role,
        cites_expected=cites_expected(shown, case.citations) if case.citations else None,
        n_citations=len(shown),
        n_ungrounded=ungrounded(shown),
        n_raw=len(raw),
        n_raw_ungrounded=ungrounded(raw),
        tokens=record.get("tokens", 0),
        seconds=record.get("seconds", 0.0),
        predicted_tier=prediction["tier"],
        expected_tier=case.tier,
    )


@dataclass
class Summary:
    """Aggregate scores of one system."""

    system: str
    n: int
    tier_accuracy: float
    tier_accuracy_hard: float
    tier_accuracy_de: float
    role_accuracy: float
    citation_correctness: float
    hallucination_rate: float
    raw_hallucination_rate: float
    citations_per_case: float
    tokens_per_case: float
    seconds_per_case: float


def _share(values: Sequence[bool]) -> float:
    return sum(values) / len(values) if values else float("nan")


def summarise(system: str, scores: Sequence[CaseScore]) -> Summary:
    cited = [s.cites_expected for s in scores if s.cites_expected is not None]
    n_cit = sum(s.n_citations for s in scores)
    n_raw = sum(s.n_raw for s in scores)
    return Summary(
        system=system,
        n=len(scores),
        tier_accuracy=_share([s.tier_ok for s in scores]),
        tier_accuracy_hard=_share([s.tier_ok for s in scores if s.hard]),
        tier_accuracy_de=_share([s.tier_ok for s in scores if s.lang == "de"]),
        role_accuracy=_share([s.role_ok for s in scores]),
        citation_correctness=_share(cited),  # type: ignore[arg-type]
        hallucination_rate=sum(s.n_ungrounded for s in scores) / n_cit if n_cit else 0.0,
        raw_hallucination_rate=sum(s.n_raw_ungrounded for s in scores) / n_raw if n_raw else 0.0,
        citations_per_case=n_cit / len(scores) if scores else 0.0,
        tokens_per_case=mean(s.tokens for s in scores) if scores else 0.0,
        seconds_per_case=mean(s.seconds for s in scores) if scores else 0.0,
    )


LABELS = {"llm_only": "LLM only", "simple_rag": "Simple RAG", "agent": "Full agent"}


def markdown_table(summaries: Sequence[Summary]) -> str:
    """Results table, ready for the README."""
    pct = lambda x: "–" if x != x else f"{100 * x:.0f}%"  # noqa: E731  (x != x: NaN)
    rows = [
        "| System | Cases | Tier accuracy | ↳ hard cases | ↳ German | Role accuracy "
        "| Citation correctness | Hallucination rate | Tokens / case |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        hallucination = pct(s.hallucination_rate)
        if s.system == "agent":
            hallucination += f" (before verification: {pct(s.raw_hallucination_rate)})"
        rows.append(
            f"| {LABELS.get(s.system, s.system)} | {s.n} | {pct(s.tier_accuracy)} "
            f"| {pct(s.tier_accuracy_hard)} | {pct(s.tier_accuracy_de)} | {pct(s.role_accuracy)} "
            f"| {pct(s.citation_correctness)} | {hallucination} | {s.tokens_per_case:,.0f} |"
        )
    return "\n".join(rows)
