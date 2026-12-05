"""Documents and API tests (no network; the agent runs on a scripted LLM)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from copilot.agent.graph import Copilot
from copilot.documents import compliance_report, filename, model_card
from copilot.ingest.parser import parse_file
from copilot.retrieval.dense import DenseIndex
from copilot.retrieval.hybrid import HybridRetriever
from test_agent import HIGH_RISK_CV, ScriptedLLM, ZeroEmbedder

ACT_TEXT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ai_act_en.txt"
pytestmark = pytest.mark.skipif(not ACT_TEXT.exists(), reason="bundled Act text missing")


@pytest.fixture(scope="module")
def copilot() -> Copilot:
    chunks = parse_file(ACT_TEXT)
    retriever = HybridRetriever(
        chunks, ZeroEmbedder(), DenseIndex(np.zeros((len(chunks), 2), np.float32)), None
    )
    return Copilot(retriever, ScriptedLLM(high_risk=HIGH_RISK_CV), use_langgraph=False)


def test_model_card(copilot: Copilot) -> None:
    result = copilot.run("A CV ranking tool.")
    card = model_card(result, "A CV ranking tool.", "test-model")
    assert card.startswith("# Model card (draft)")
    assert "**High-risk**" in card and "Annex III(4)" in card and "Deployer" in card
    assert "[to be completed]" in card  # never invents unknown fields
    assert "test-model" in card


def test_report_contains_trace_checklist_and_sources(copilot: Copilot) -> None:
    result = copilot.run("A CV ranking tool.")
    report = compliance_report(result, "A CV ranking tool.")
    for expected in ["## Reasoning", "verified", "- [ ] Use the system in accordance",
                     "## Source passages", "to analyse and filter job applications", "## Method",
                     "**Answer:** Deployer"]:  # fmt: skip
        assert expected in report


def test_documents_in_german(copilot: Copilot) -> None:
    result = copilot.run("Ein Tool.", language="de")
    report = compliance_report(result, "Ein Tool.")
    assert "Bericht zur Einhaltung" in report and "englischen Fassung" in report
    assert filename("report", "de").startswith("compliance-report-") and filename("report", "de").endswith("-de.md")


def test_documents_need_complete_result(copilot: Copilot) -> None:
    vague = ScriptedLLM(extract={"summary": "x", "questions": ["What is it for?"]})
    result = Copilot(copilot.nodes.retriever, vague, use_langgraph=False).run("x")
    with pytest.raises(ValueError):
        model_card(result, "x")


# --------------------------------------------------------------------------
# FastAPI
# --------------------------------------------------------------------------
@pytest.fixture()
def client(copilot: Copilot):  # type: ignore[no-untyped-def]
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from copilot.api.app import app

    app.state.copilot = copilot  # skip loading the real models
    with TestClient(app) as test_client:
        yield test_client


def test_api_classify_provisions_documents(client) -> None:  # type: ignore[no-untyped-def]
    assert client.get("/health").json()["status"] == "ok"

    response = client.post("/classify", json={"description": "A tool that ranks job applicants' CVs."})
    assert response.status_code == 200
    result = response.json()
    assert result["tier"] == "high_risk" and result["role"] == "deployer"

    passages = client.get("/provisions", params={"citation": "Annex III(4)"}).json()["passages"]
    assert "recruitment" in passages[0]["text"]
    assert client.get("/provisions", params={"citation": "Article 999"}).status_code == 404

    doc = client.post("/documents", json={"kind": "report", "description": "x", "result": result})
    assert doc.status_code == 200 and doc.json()["markdown"].startswith("# EU AI Act compliance report")


def test_api_validates_input(client) -> None:  # type: ignore[no-untyped-def]
    assert client.post("/classify", json={"description": "short"}).status_code == 422
    assert client.post("/classify", json={"description": "x" * 20, "language": "fr"}).status_code == 422


# --------------------------------------------------------------------------
# Translations (Stage 6)
# --------------------------------------------------------------------------
def test_every_string_has_german() -> None:
    from copilot.i18n import TRANSLATIONS

    assert [k for k, v in TRANSLATIONS.items() if "de" not in v] == []


def test_every_obligation_has_german() -> None:
    from copilot.agent.provisions import all_rules
    from copilot.i18n import OBLIGATIONS_DE

    ids = {rule.id for rule in all_rules()}
    assert ids == set(OBLIGATIONS_DE), ids ^ set(OBLIGATIONS_DE)


def test_german_checklist(copilot: Copilot) -> None:
    result = copilot.run("Ein Tool.", language="de")
    texts = [o.text for o in result.obligations]
    assert any("Betriebsanleitung" in text for text in texts)
    assert "(hoch)" in compliance_report(result, "Ein Tool.")
