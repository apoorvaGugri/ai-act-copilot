"""The three systems compared in the evaluation.

All three use the same model, temperature and output format, so the only
difference is how much structure and evidence surrounds the model:

  llm_only    one call, no retrieved text: the model answers and cites
              from what it remembers about the AI Act.
  simple_rag  one call with the top-8 passages from hybrid search on the
              raw description (the usual "RAG" baseline).
  agent       the full Stage 2 graph: fact extraction, one check per legal
              question with the decisive provisions loaded by citation,
              role step, and citation verification.

Each returns a :class:`Prediction`, the common shape the metrics read.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from copilot.agent.graph import Copilot
from copilot.agent.llm import LLM, complete_json
from copilot.agent.prompts import LANGUAGE_NAMES, format_provisions
from copilot.agent.schemas import EvidenceDraft, Role, Tier
from copilot.retrieval.hybrid import HybridRetriever

SystemName = Literal["llm_only", "simple_rag", "agent"]
SYSTEMS: tuple[SystemName, ...] = ("llm_only", "simple_rag", "agent")

# Bump a version when a change alters that system's answers. Saved runs of
# an older version are treated as missing, so the results table always
# reflects the current code.
#   agent v2: Article 5(1)(c) guidance after the agent misread a hiring
#             chatbot as social scoring (case hr-chatbot-interview).
SYSTEM_VERSIONS: dict[str, int] = {"llm_only": 1, "simple_rag": 1, "agent": 2}
RAG_TOP_K = 8


class Prediction(BaseModel):
    """What one system said about one case."""

    tier: Tier | None
    role: Role | None
    citations: list[EvidenceDraft]  # what the user is shown
    # Before the agent's verifier removed anything (same as citations for baselines).
    raw_citations: list[EvidenceDraft] = Field(default_factory=list)
    reasoning: str = ""
    detail: dict | None = None  # full AgentResult for the agent


class BaselineDraft(BaseModel):
    """JSON the baselines are asked for (one call, no tools)."""

    tier: Tier
    role: Role | Literal["unclear"] = "unclear"
    reasoning: str = ""
    citations: list[EvidenceDraft] = Field(default_factory=list)


BASELINE_SYSTEM = """You are an expert on the EU Artificial Intelligence Act (Regulation (EU) 2024/1689).
Write the "reasoning" field in {language}. Keep quotes in the original English of the Act.
Reply with one JSON object and nothing else."""

BASELINE_TASK = """Classify the AI system described below under the EU AI Act.

Decide:
- "tier": "prohibited" (a practice in Article 5), "high_risk" (Article 6 with Annex I or Annex III),
  "limited_risk" (only the transparency obligations of Article 50 apply) or "minimal_risk".
  If several apply, give the strictest.
- "role" of the organisation describing the system: "provider", "deployer", "importer", "distributor" or "unclear".
- "citations": the specific provisions that support the tier (e.g. "Article 5(1)(f)", "Annex III(4)"),
  each with a "quote" of at most 25 words copied word-for-word from that provision.
{source_rule}
AI SYSTEM
\"\"\"{description}\"\"\"
{passages}
Reply with JSON: {{"tier": "...", "role": "...", "reasoning": "...", "citations": [{{"citation": "...", "quote": "..."}}]}}"""

SOURCE_RULES = {
    "llm_only": "Use your own knowledge of the Act.",
    "simple_rag": "Use ONLY the provisions given below, and cite them by the label in square brackets.",
}


class SystemRunner:
    """Runs any of the three systems on one description."""

    def __init__(self, retriever: HybridRetriever, llm: LLM):
        self.retriever = retriever
        self.llm = llm
        self.copilot = Copilot(retriever, llm)

    def predict(self, system: SystemName, description: str, lang: str) -> Prediction:
        if system == "agent":
            return self._agent(description, lang)
        return self._baseline(system, description, lang)

    def _baseline(self, system: SystemName, description: str, lang: str) -> Prediction:
        passages = ""
        if system == "simple_rag":
            hits = self.retriever.search(description, top_k=RAG_TOP_K, kinds=["article", "annex"])
            passages = "\nPROVISIONS\n" + format_provisions([h.chunk for h in hits]) + "\n"
        draft = complete_json(
            self.llm,
            BASELINE_SYSTEM.format(language=LANGUAGE_NAMES.get(lang, "English")),
            BASELINE_TASK.format(
                source_rule=SOURCE_RULES[system], description=description, passages=passages
            ),
            BaselineDraft,
        )
        return Prediction(
            tier=draft.tier,
            role=None if draft.role == "unclear" else draft.role,
            citations=draft.citations,
            raw_citations=draft.citations,
            reasoning=draft.reasoning,
        )

    def _agent(self, description: str, lang: str) -> Prediction:
        # The evaluation is non-interactive: never stop for questions.
        result = self.copilot.run(description, language=lang, allow_assumptions=True)  # type: ignore[arg-type]
        shown = [e for step in result.trace for e in step.evidence]
        raw = shown + [e for step in result.trace for e in step.rejected]
        to_draft = lambda e: EvidenceDraft(citation=e.citation, quote=e.quote)  # noqa: E731
        return Prediction(
            tier=result.tier,
            role=result.role,
            citations=[to_draft(e) for e in shown],
            raw_citations=[to_draft(e) for e in raw],
            reasoning=" | ".join(f"{s.step}: {s.applies}" for s in result.trace),
            detail=result.model_dump(),
        )
