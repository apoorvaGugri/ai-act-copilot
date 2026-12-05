"""The agent's steps. Each public method is one node of the graph.

    extract ─► (key facts missing?) ─► clarify ─► END
       │
       ▼
    check_prohibited ─► (prohibited?) ─────────────────┐
       │                                               ▼
       ▼                                         determine_role
    check_high_risk ─► check_transparency ──────────►  │
                                                       ▼
                                                   finalize ─► END

(Node names differ from state keys such as "role": LangGraph requires it.)

Every legal check follows the same recipe (``_check``):

  1. Gather text: the provisions that decide the question, loaded by
     citation, plus a few passages from hybrid search for context.
  2. Ask the model for a JSON verdict with (citation, quote) evidence.
  3. Verify the evidence against the text it was shown (``verify.py``).
  4. Ground the verdict: a "yes" without a verified decisive citation is
     downgraded to "unclear", and the user is told why.

The tier, the confidence score and the checklist are then computed in
``finalize`` with plain Python rules, not by the model.
"""

from __future__ import annotations

import logging
from typing import Sequence

from copilot.agent import prompts
from copilot.agent.llm import LLM, complete_json
from copilot.agent.provisions import (
    BY_TIER,
    EXEMPTION,
    FIXED_PROVISIONS,
    TRANSPARENCY,
    TRANSPARENCY_TIMING,
    ObligationRule,
    is_decisive,
)
from copilot.agent.schemas import (
    AgentResult,
    AgentState,
    FactsDraft,
    Obligation,
    Passage,
    Role,
    RoleDraft,
    StepDraft,
    StepName,
    StepResult,
    SystemFacts,
    Tier,
)
from copilot.agent.verify import has_verified, verify_evidence
from copilot.config import Settings
from copilot.i18n import t
from copilot.ingest.models import Chunk
from copilot.retrieval.hybrid import HybridRetriever

log = logging.getLogger(__name__)

# Facts without which the classification is guesswork.
KEY_FACTS = ("purpose", "affected_persons", "actor")
MAX_QUESTIONS = 3

# Prefix for the supplementary hybrid-search query of each step.
SEARCH_HINTS: dict[StepName, str] = {
    "prohibited": "prohibited AI practice",
    "high_risk": "high-risk AI system intended to be used for",
    "transparency": "transparency obligation towards natural persons",
}

# Confidence words from the model -> numbers for the overall score.
CONFIDENCE_VALUE = {"high": 0.9, "medium": 0.7, "low": 0.5}
UNCLEAR_PENALTY = 0.8  # per check that could not be decided
FLAGGED_PENALTY = 0.9  # if any quote failed verification
ASSUMED_PENALTY = 0.9  # if key facts were missing and assumed


def _unique(items: Sequence[str]) -> list[str]:
    """Remove duplicates, keep order."""
    return list(dict.fromkeys(items))


class AgentNodes:
    """Holds the retriever and model; public methods are the graph nodes.

    Every node takes the current state and returns only the keys it
    changes, so it can run under LangGraph or the plain runner in graph.py.
    """

    def __init__(self, retriever: HybridRetriever, llm: LLM, settings: Settings):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    # ------------------------------------------------------------------
    # a. Fact extraction and follow-up questions
    # ------------------------------------------------------------------
    def extract(self, state: AgentState) -> dict:
        lang = state.get("language", "en")
        user = prompts.EXTRACT.format(
            description=state["description"],
            answers=prompts.format_answers(state.get("answers")),
            language=prompts.LANGUAGE_NAMES.get(lang, "English"),
        )
        draft = complete_json(self.llm, prompts.system_prompt(lang), user, FactsDraft)
        missing = [name for name in KEY_FACTS if not getattr(draft, name)]
        facts = SystemFacts(**draft.model_dump(exclude={"questions"}), missing=missing)

        # Ask only once: if the user already answered (or asked us to
        # proceed), carry on and record what was assumed instead.
        questions: list[str] = []
        warnings = list(state.get("warnings", []))
        if missing and not state.get("allow_assumptions") and not state.get("answers"):
            questions = draft.questions[:MAX_QUESTIONS] or [
                t(f"question.{name}", lang) for name in missing
            ]
        elif missing:
            warnings.append(t("warn.assumed", lang, fields=", ".join(missing)))
        return {"facts": facts, "questions": questions, "warnings": warnings, "steps": {}}

    def clarify(self, state: AgentState) -> dict:
        """Stop and return the follow-up questions to the user."""
        result = AgentResult(
            status="needs_clarification",
            language=state.get("language", "en"),
            questions=state["questions"],
            facts=state["facts"],
            warnings=state.get("warnings", []),
        )
        return {"result": result}

    # ------------------------------------------------------------------
    # b. The three legal checks
    # ------------------------------------------------------------------
    def check_prohibited(self, state: AgentState) -> dict:
        return self._check("prohibited", state)

    def check_high_risk(self, state: AgentState) -> dict:
        return self._check("high_risk", state)

    def check_transparency(self, state: AgentState) -> dict:
        return self._check("transparency", state)

    def _gather(self, step: StepName, facts: SystemFacts) -> tuple[list[Chunk], list[str]]:
        """Decisive provisions by citation + top hybrid-search passages."""
        chunks = [c for cit in FIXED_PROVISIONS[step] for c in self.retriever.get(cit)]
        queries: list[str] = []
        if step in SEARCH_HINTS and self.settings.supplementary_k > 0:
            seen = {c.chunk_id for c in chunks}
            query = f"{SEARCH_HINTS[step]}: {facts.purpose or facts.summary}"
            queries.append(query)
            hits = self.retriever.search(
                query,
                top_k=self.settings.supplementary_k,
                kinds=["article", "annex"],
                where=lambda c: c.chunk_id not in seen,
            )
            chunks += [hit.chunk for hit in hits]
        return chunks, queries

    def _check(self, step: StepName, state: AgentState) -> dict:
        lang = state.get("language", "en")
        chunks, queries = self._gather(step, state["facts"])
        user = prompts.STEP.format(
            task=prompts.STEP_TASKS[step],
            facts=prompts.format_facts(state["facts"]),
            provisions=prompts.format_provisions(chunks),
        )
        draft = complete_json(self.llm, prompts.system_prompt(lang), user, StepDraft)

        # d. Verification: every citation is checked against the shown text.
        kept, rejected = verify_evidence(draft.evidence, chunks, self.retriever.get)
        result = StepResult(
            step=step,
            applies=draft.applies,
            reasoning=draft.reasoning,
            confidence=draft.confidence,
            evidence=kept,
            rejected=rejected,
            retrieved=_unique([c.citation for c in chunks]),
            queries=queries,
            exemption_6_3=draft.exemption_6_3 and step == "high_risk",
        )
        warnings = self._ground(result, lang)
        return {
            "steps": {**state.get("steps", {}), step: result},
            "warnings": state.get("warnings", []) + warnings,
        }

    def _ground(self, result: StepResult, lang: str) -> list[str]:
        """Apply the verification outcome to the verdict; return warnings."""
        name = t(f"step.{result.step}", lang)
        warnings: list[str] = []
        if result.rejected:
            warnings.append(t("warn.removed", lang, step=name, n=len(result.rejected)))
        flagged = sum(e.status == "quote_mismatch" for e in result.evidence)
        if flagged:
            warnings.append(t("warn.flagged", lang, step=name, n=flagged))

        decisive = lambda citation: is_decisive(result.step, citation)  # noqa: E731
        if result.applies == "yes" and not has_verified(result.evidence, decisive):
            result.applies = "unclear"
            result.grounded = False
            result.confidence = "low"
            result.notes.append("Downgraded: no verified citation from a decisive provision.")
            warnings.append(t("warn.ungrounded", lang, step=name))
        if result.exemption_6_3 and not has_verified(
            result.evidence, lambda c: c.startswith(("Annex III", "Article 6(3)"))
        ):
            result.exemption_6_3 = False
            result.notes.append("Article 6(3) exemption dropped: Annex III match not verified.")
        if result.applies == "unclear":
            warnings.append(t("warn.unclear", lang, step=name))
        return warnings

    # ------------------------------------------------------------------
    # c. Role determination
    # ------------------------------------------------------------------
    def determine_role(self, state: AgentState) -> dict:
        lang = state.get("language", "en")
        chunks = [c for cit in FIXED_PROVISIONS["role"] for c in self.retriever.get(cit)]
        user = prompts.ROLE.format(
            facts=prompts.format_facts(state["facts"]),
            provisions=prompts.format_provisions(chunks),
        )
        draft = complete_json(self.llm, prompts.system_prompt(lang), user, RoleDraft)
        kept, rejected = verify_evidence(draft.evidence, chunks, self.retriever.get)

        role: Role | None = None if draft.role == "unclear" else draft.role
        notes: list[str] = []
        if role and not has_verified(kept, lambda c: is_decisive("role", c)):
            notes.append(f"Role '{role}' dropped: definition not verified in the text.")
            role = None
        result = StepResult(
            step="role",
            applies="yes" if role else "unclear",
            reasoning=draft.reasoning,
            confidence=draft.confidence if role else "low",
            evidence=kept,
            rejected=rejected,
            retrieved=_unique([c.citation for c in chunks]),
            grounded=role is not None or draft.role == "unclear",
            notes=notes,
        )
        warnings = [] if role else [t("warn.role_unknown", lang)]
        return {
            "role": role,
            "steps": {**state.get("steps", {}), "role": result},
            "warnings": state.get("warnings", []) + warnings,
        }

    # ------------------------------------------------------------------
    # e. Final, validated output
    # ------------------------------------------------------------------
    def finalize(self, state: AgentState) -> dict:
        lang = state.get("language", "en")
        steps = state.get("steps", {})
        role = state.get("role")
        tier = self._tier(steps)
        result = AgentResult(
            status="complete",
            language=lang,
            facts=state["facts"],
            tier=tier,
            confidence=self._confidence(tier, steps, state["facts"]),
            role=role,
            role_reasoning=steps["role"].reasoning if "role" in steps else None,
            trace=[steps[name] for name in ("prohibited", "high_risk", "transparency", "role") if name in steps],
            passages=self._passages(steps.values()),
            obligations=self._obligations(tier, steps, role, lang),
            warnings=_unique(state.get("warnings", []) + [t("warn.not_legal_advice", lang)]),
        )  # fmt: skip
        return {"result": result}

    @staticmethod
    def _tier(steps: dict[str, StepResult]) -> Tier:
        """Strictest tier whose check came out as a grounded "yes"."""
        for step, tier in (
            ("prohibited", "prohibited"),
            ("high_risk", "high_risk"),
            ("transparency", "limited_risk"),
        ):
            if step in steps and steps[step].applies == "yes":
                return tier  # type: ignore[return-value]
        return "minimal_risk"

    @staticmethod
    def _confidence(tier: Tier, steps: dict[str, StepResult], facts: SystemFacts) -> float:
        """Overall confidence in [0, 1], derived from the trace.

        Start from the model's confidence in the check that set the tier
        (for minimal risk: the least confident "no"), then discount for
        each undecided check, unverifiable quotes and assumed facts.
        """
        checks = [steps[n] for n in ("prohibited", "high_risk", "transparency") if n in steps]
        deciding = {"prohibited": "prohibited", "high_risk": "high_risk", "limited_risk": "transparency"}
        if tier in deciding:
            score = CONFIDENCE_VALUE[steps[deciding[tier]].confidence]
        else:
            score = min((CONFIDENCE_VALUE[s.confidence] for s in checks), default=0.5)
        score *= UNCLEAR_PENALTY ** sum(s.applies == "unclear" for s in checks)
        if any(e.status == "quote_mismatch" for s in checks for e in s.evidence):
            score *= FLAGGED_PENALTY
        if facts.missing:
            score *= ASSUMED_PENALTY
        return round(score, 2)

    def _passages(self, steps: Sequence[StepResult]) -> list[Passage]:
        """Source text for every citation kept in the trace."""
        passages: list[Passage] = []
        for citation in _unique([e.citation for s in steps for e in s.evidence]):
            for chunk in self.retriever.get(citation):
                if chunk.citation == citation:
                    passages.append(
                        Passage(
                            citation=chunk.citation,
                            header=chunk.header,
                            text=chunk.text,
                            context=chunk.context,
                            page_start=chunk.page_start,
                            page_end=chunk.page_end,
                        )
                    )
        return passages

    @staticmethod
    def _obligations(
        tier: Tier, steps: dict[str, StepResult], role: Role | None, lang: str
    ) -> list[Obligation]:
        """Checklist from the obligations table, marked for the user's role."""
        rules: list[ObligationRule] = list(BY_TIER[tier])
        if tier != "prohibited":
            high = steps.get("high_risk")
            if high and high.exemption_6_3 and tier != "high_risk":
                rules += EXEMPTION
            transparency = steps.get("transparency")
            if transparency and transparency.applies == "yes":
                matched = sorted(
                    {e.citation for e in transparency.evidence if e.status == "verified"}
                    & TRANSPARENCY.keys()
                )
                rules += [TRANSPARENCY[c] for c in matched]
                if matched:
                    rules.append(TRANSPARENCY_TIMING)
        if role == "provider":
            rules = [r for r in rules if r.id != "becomes-provider"]

        def applies(addressee: str) -> bool:
            if addressee == "all":
                return True
            if role is None:  # unknown role: show the two common ones
                return addressee in ("provider", "deployer")
            return addressee == role

        seen: set[str] = set()
        out: list[Obligation] = []
        for rule in rules:
            if rule.id in seen:
                continue
            seen.add(rule.id)
            out.append(
                Obligation(
                    id=rule.id,
                    text=rule.text.get(lang, rule.text["en"]),
                    citation=rule.citation,
                    addressee=rule.addressee,  # type: ignore[arg-type]
                    applies_to_you=applies(rule.addressee),
                )
            )
        return out
