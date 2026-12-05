"""Agent tests: real AI Act text, scripted language model, no network.

The retriever runs on the real parsed Act (with a dummy embedder), so the
citation verifier is tested against the actual legal wording. The LLM is
replaced by ``ScriptedLLM``, which answers each prompt type with a fixed
JSON reply chosen by the test.
"""

from __future__ import annotations

import email.message
import io
import json
import urllib.error
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from copilot.agent.graph import Copilot
from copilot.agent.llm import LLMError, OpenAICompatibleClient, complete_json, extract_json
from copilot.agent.provisions import FIXED_PROVISIONS, all_rules
from copilot.agent.schemas import FactsDraft
from copilot.agent.verify import canonical, quote_in_text
from copilot.ingest.parser import parse_file
from copilot.retrieval.dense import DenseIndex
from copilot.retrieval.hybrid import HybridRetriever

ACT_TEXT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ai_act_en.txt"
pytestmark = pytest.mark.skipif(not ACT_TEXT.exists(), reason="bundled Act text missing")


class ZeroEmbedder:
    """Dense side switched off: every vector is zero, BM25 does the search."""

    name = "zero"

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return np.zeros((len(texts), 2), dtype=np.float32)

    encode_passages = encode_queries


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    chunks = parse_file(ACT_TEXT)
    dense = DenseIndex(np.zeros((len(chunks), 2), dtype=np.float32))
    return HybridRetriever(chunks, ZeroEmbedder(), dense, reranker=None)


# --------------------------------------------------------------------------
# Scripted LLM
# --------------------------------------------------------------------------
FACTS_FULL = {
    "summary": "A company uses software that ranks job applicants' CVs.",
    "purpose": "rank and filter job applications",
    "sector": "HR",
    "users": "recruiters",
    "affected_persons": "job applicants",
    "data": ["CVs"],
    "autonomy": "recruiters review the ranking",
    "actor": "uses a tool bought from a vendor",
    "questions": [],
}
NO = {"applies": "no", "reasoning": "Not applicable.", "confidence": "high", "evidence": []}


def ev(citation: str, quote: str) -> dict:
    return {"citation": citation, "quote": quote}


class ScriptedLLM:
    """Returns the scripted reply for whichever check the prompt is about."""

    def __init__(self, **replies: dict | str):
        self.replies = {"extract": FACTS_FULL, "prohibited": NO, "high_risk": NO,
                        "transparency": NO, "role": ROLE_DEPLOYER, **replies}  # fmt: skip
        self.calls: list[str] = []

    def chat(self, messages: list[dict[str, str]]) -> str:
        prompt = messages[1]["content"]
        kind = next(
            k for k, marker in [
                ("extract", "Extract facts"), ("prohibited", "PROHIBITED AI practice"),
                ("high_risk", "HIGH-RISK under"), ("transparency", "TRANSPARENCY obligation"),
                ("role", "Determine the ROLE"),
            ] if marker in prompt
        )  # fmt: skip
        self.calls.append(kind)
        reply = self.replies[kind]
        return reply if isinstance(reply, str) else json.dumps(reply)


ROLE_DEPLOYER = {
    "role": "deployer",
    "reasoning": "The company uses the system under its authority.",
    "confidence": "high",
    "evidence": [ev("Article 3(4)", "‘deployer’ means a natural or legal person")],
}
HIGH_RISK_CV = {
    "applies": "yes",
    "reasoning": "Recruitment systems are listed in Annex III.",
    "confidence": "high",
    "evidence": [
        ev("Annex III(4)", "to analyse and filter job applications, and to evaluate candidates"),
        ev("Article 6(2)", "AI systems referred to in Annex III shall be considered to be high-risk"),
    ],
}


def run(retriever: HybridRetriever, llm: ScriptedLLM, **kwargs) -> object:
    return Copilot(retriever, llm, use_langgraph=False).run("A CV ranking tool.", **kwargs)


# --------------------------------------------------------------------------
# End-to-end behaviour
# --------------------------------------------------------------------------
def test_high_risk_deployer(retriever: HybridRetriever) -> None:
    result = run(retriever, ScriptedLLM(high_risk=HIGH_RISK_CV))
    assert result.status == "complete"
    assert (result.tier, result.role) == ("high_risk", "deployer")
    high = result.trace[1]
    assert [e.status for e in high.evidence] == ["verified", "verified"]
    assert "Annex III(4)" in high.retrieved and high.grounded
    mine = {o.id for o in result.obligations if o.applies_to_you}
    assert {"use-as-instructed", "inform-workers", "ai-literacy"} <= mine
    assert "risk-management" not in mine  # a provider duty
    assert {p.citation for p in result.passages} >= {"Annex III(4)", "Article 6(2)"}
    assert result.confidence == 0.9


def test_prohibited_skips_other_checks(retriever: HybridRetriever) -> None:
    prohibited = {
        "applies": "yes",
        "reasoning": "Emotion recognition at the workplace.",
        "confidence": "high",
        "evidence": [ev("Article 5(1)(f)", "to infer emotions of a natural person in the areas of workplace")],
    }
    llm = ScriptedLLM(prohibited=prohibited)
    result = run(retriever, llm)
    assert result.tier == "prohibited"
    assert llm.calls == ["extract", "prohibited", "role"]
    assert {o.id for o in result.obligations} >= {"stop", "fines"}


def test_hallucinated_citations_are_removed_and_verdict_downgraded(
    retriever: HybridRetriever,
) -> None:
    fake = {
        "applies": "yes",
        "reasoning": "Made up.",
        "confidence": "high",
        "evidence": [
            ev("Article 5(1)(z)", "this point does not exist"),  # no such provision
            ev("Article 99(3)", "administrative fines of up to 35 000 000 EUR"),  # real, not shown
        ],
    }
    result = run(retriever, ScriptedLLM(prohibited=fake))
    step = result.trace[0]
    assert step.applies == "unclear" and not step.grounded
    assert [e.status for e in step.rejected] == ["unknown_citation", "not_in_context"]
    assert step.evidence == []
    assert result.tier == "minimal_risk"  # other checks said no
    assert any("downgraded" in w for w in result.warnings)


def test_wrong_quote_is_flagged(retriever: HybridRetriever) -> None:
    misquoted = {**HIGH_RISK_CV, "evidence": [ev("Annex III(4)", "AI systems that rank CVs are always high-risk")]}
    result = run(retriever, ScriptedLLM(high_risk=misquoted))
    step = result.trace[1]
    assert step.evidence[0].status == "quote_mismatch"
    assert step.applies == "unclear"  # flagged evidence alone cannot carry a "yes"


def test_chatbot_is_limited_risk(retriever: HybridRetriever) -> None:
    chatbot = {
        "applies": "yes",
        "reasoning": "It interacts with customers.",
        "confidence": "high",
        "evidence": [ev("Article 50(1)", "AI systems intended to interact directly with natural persons")],
    }
    result = run(retriever, ScriptedLLM(transparency=chatbot))
    assert result.tier == "limited_risk"
    assert {"disclose-ai", "disclosure-timing"} <= {o.id for o in result.obligations}


def test_exemption_6_3(retriever: HybridRetriever) -> None:
    exempt = {
        "applies": "no",
        "reasoning": "Only a preparatory task.",
        "confidence": "medium",
        "exemption_6_3": True,
        "evidence": [ev("Annex III(4)", "to analyse and filter job applications")],
    }
    result = run(retriever, ScriptedLLM(high_risk=exempt))
    assert result.tier == "minimal_risk"
    assert {"document-exemption", "register-exemption"} <= {o.id for o in result.obligations}


def test_asks_follow_up_questions_then_continues(retriever: HybridRetriever) -> None:
    vague = {**FACTS_FULL, "actor": None, "questions": ["Do you build or use it?"]}
    first = run(retriever, ScriptedLLM(extract=vague))
    assert first.status == "needs_clarification"
    assert first.questions == ["Do you build or use it?"] and first.facts.missing == ["actor"]

    second = run(retriever, ScriptedLLM(extract=vague), answers={"Do you build or use it?": ""})
    assert second.status == "complete"
    assert any("actor" in w for w in second.warnings) and second.confidence < 0.9


def test_german_output_language(retriever: HybridRetriever) -> None:
    result = run(retriever, ScriptedLLM(high_risk=HIGH_RISK_CV), language="de")
    assert result.language == "de"
    assert any("Rechtsberatung" in w for w in result.warnings)


def test_unknown_role_lists_provider_and_deployer_duties(retriever: HybridRetriever) -> None:
    unclear = {"role": "unclear", "reasoning": "Not stated.", "confidence": "low", "evidence": []}
    result = run(retriever, ScriptedLLM(high_risk=HIGH_RISK_CV, role=unclear))
    mine = {o.id for o in result.obligations if o.applies_to_you}
    assert result.role is None and {"risk-management", "use-as-instructed"} <= mine
    assert "importer-verify" not in mine


def test_node_names_do_not_clash_with_state_keys() -> None:
    from copilot.agent.graph import EDGES
    from copilot.agent.schemas import AgentState

    assert not set(EDGES) & set(AgentState.__annotations__)


def test_langgraph_and_fallback_agree(retriever: HybridRetriever) -> None:
    pytest.importorskip("langgraph")
    results = [
        Copilot(retriever, ScriptedLLM(high_risk=HIGH_RISK_CV), use_langgraph=flag).run("x")
        for flag in (True, False)
    ]
    assert results[0].model_dump() == results[1].model_dump()


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def test_every_hardcoded_citation_exists(retriever: HybridRetriever) -> None:
    citations = [r.citation for r in all_rules()]
    citations += [c for group in FIXED_PROVISIONS.values() for c in group]
    missing = [c for c in citations if not retriever.get(c)]
    assert missing == []


def test_canonical_citations() -> None:
    assert canonical("Annex III, point 4") == "annex iii(4)"
    assert canonical("Art. 5 (1), point (f)") == "article 5(1)(f)"
    assert canonical("[Article 50(1)]") == "article 50(1)"


def test_quote_matching() -> None:
    text = "AI systems intended to be used for the recruitment or selection of natural persons"
    assert quote_in_text("used for the recruitment or selection", text)
    assert quote_in_text("intended to be used ... natural persons", text)  # ellipsis
    assert quote_in_text("used for recruitment or selection of natural persons", text)  # one word dropped
    assert not quote_in_text("used for ranking CVs automatically", text)
    assert not quote_in_text("recruitment", text)  # too short to prove anything


def test_json_extraction_and_repair() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    class Flaky:
        def __init__(self) -> None:
            self.replies = ["Sure! Here it is:", json.dumps({"summary": "ok"})]

        def chat(self, messages: list[dict[str, str]]) -> str:
            return self.replies.pop(0)

    assert complete_json(Flaky(), "s", "u", FactsDraft).summary == "ok"


def test_client_waits_on_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    client = OpenAICompatibleClient("http://x", "key", "m", sleep=waits.append)
    headers = email.message.Message()
    headers["retry-after"] = "7"
    responses: list[object] = [
        urllib.error.HTTPError("http://x", 429, "Too Many Requests", headers, io.BytesIO(b"")),
        {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 5}},
    ]

    def fake_post(payload: dict) -> dict:
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item  # type: ignore[return-value]

    monkeypatch.setattr(client, "_post", fake_post)
    assert client.chat([{"role": "user", "content": "hi"}]) == "{}"
    assert waits == [8.0] and client.usage["prompt_tokens"] == 5


def test_client_requires_key() -> None:
    with pytest.raises(LLMError, match="API key"):
        OpenAICompatibleClient("http://x", "", "m")
