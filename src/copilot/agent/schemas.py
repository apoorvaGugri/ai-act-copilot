"""Typed data that flows through the agent and comes out of it.

Two groups of models:

  * ``*Draft`` models describe the JSON we ask the language model for.
    They are validated on arrival, so a malformed answer fails loudly
    (and triggers one repair attempt) instead of corrupting the result.
  * The remaining models are the agent's own, verified output.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

Language = Literal["en", "de"]
Tier = Literal["prohibited", "high_risk", "limited_risk", "minimal_risk"]
Role = Literal["provider", "deployer", "importer", "distributor"]
Answer = Literal["yes", "no", "unclear"]
Confidence = Literal["high", "medium", "low"]
EvidenceStatus = Literal[
    "verified",  # citation was shown to the model and the quote is in its text
    "quote_mismatch",  # citation is fine, quote not found in it -> flagged
    "not_in_context",  # real provision, but not among the retrieved passages -> removed
    "unknown_citation",  # no such provision in the Act -> removed
]
StepName = Literal["prohibited", "high_risk", "transparency", "role"]


# --------------------------------------------------------------------------
# What the language model is asked to return
# --------------------------------------------------------------------------
class FactsDraft(BaseModel):
    """Structured facts extracted from the user's free-text description.

    Every field is optional: the model must leave a field empty rather
    than guess, because missing facts drive the follow-up questions.
    """

    summary: str = Field(description="Neutral English restatement of the system")
    purpose: str | None = None  # what the system is for
    sector: str | None = None  # e.g. HR, banking, education, healthcare
    users: str | None = None  # who operates the system
    affected_persons: str | None = None  # whose data or lives it touches
    data: list[str] = Field(default_factory=list)  # kinds of data processed
    autonomy: str | None = None  # how far outputs are acted on without human review
    actor: str | None = None  # what the describing organisation does: builds / uses / imports / resells
    questions: list[str] = Field(default_factory=list)  # follow-ups for missing key facts


class EvidenceDraft(BaseModel):
    """One citation the model offers in support of its answer."""

    citation: str
    quote: str = ""


class StepDraft(BaseModel):
    """The model's answer for one legal check."""

    applies: Answer
    reasoning: str
    confidence: Confidence = "medium"
    evidence: list[EvidenceDraft] = Field(default_factory=list)
    # High-risk step only: Annex III matched, but the Article 6(3) exemption applies.
    exemption_6_3: bool = False


class RoleDraft(BaseModel):
    """The model's answer for the role determination."""

    role: Role | Literal["unclear"]
    reasoning: str
    confidence: Confidence = "medium"
    evidence: list[EvidenceDraft] = Field(default_factory=list)


# --------------------------------------------------------------------------
# What the agent returns
# --------------------------------------------------------------------------
class SystemFacts(BaseModel):
    """Extracted facts, plus which key facts are still unknown."""

    summary: str
    purpose: str | None = None
    sector: str | None = None
    users: str | None = None
    affected_persons: str | None = None
    data: list[str] = Field(default_factory=list)
    autonomy: str | None = None
    actor: str | None = None
    missing: list[str] = Field(default_factory=list)  # names of missing key facts


class Evidence(BaseModel):
    """A citation after verification against the retrieved text."""

    citation: str  # canonical citation of the matched passage
    quote: str
    status: EvidenceStatus


class StepResult(BaseModel):
    """One entry of the reasoning trace."""

    step: StepName
    applies: Answer
    reasoning: str
    confidence: Confidence
    evidence: list[Evidence] = Field(default_factory=list)  # verified or flagged
    rejected: list[Evidence] = Field(default_factory=list)  # removed as ungrounded
    retrieved: list[str] = Field(default_factory=list)  # citations shown to the model
    queries: list[str] = Field(default_factory=list)  # hybrid-search queries used
    grounded: bool = True  # False if a "yes" lost all its decisive evidence
    exemption_6_3: bool = False
    notes: list[str] = Field(default_factory=list)


class Passage(BaseModel):
    """Source text behind a citation, for display next to the result."""

    citation: str
    header: str
    text: str
    context: str | None = None
    page_start: int
    page_end: int


class Obligation(BaseModel):
    """One checklist item, tied to the provision it comes from."""

    id: str
    text: str
    citation: str
    addressee: Role | Literal["all"]  # who the Act puts this duty on
    applies_to_you: bool  # does the addressee match the determined role?


class AgentResult(BaseModel):
    """Validated final output of the agent."""

    status: Literal["complete", "needs_clarification"]
    language: Language
    questions: list[str] = Field(default_factory=list)  # when clarification is needed
    facts: SystemFacts | None = None
    tier: Tier | None = None
    confidence: float | None = None  # 0-1, computed from the trace (see nodes.py)
    role: Role | None = None
    role_reasoning: str | None = None
    trace: list[StepResult] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)
    obligations: list[Obligation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Graph state
# --------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    """Shared state passed between graph nodes.

    Each node reads what it needs and returns only the keys it changes
    (the same contract LangGraph uses).
    """

    # inputs
    description: str
    language: Language
    answers: dict[str, str]  # follow-up question -> user's answer
    allow_assumptions: bool  # proceed even if key facts are missing
    # working data
    facts: SystemFacts
    questions: list[str]
    steps: dict[str, StepResult]
    role: Role | None
    warnings: list[str]
    # output
    result: AgentResult
