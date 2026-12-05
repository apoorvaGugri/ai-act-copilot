"""FastAPI backend.

Run:
    uvicorn copilot.api.app:app --port 8000
Interactive docs: http://localhost:8000/docs

Endpoints
    GET  /health                       status and model name
    POST /classify                     description -> AgentResult (or follow-up questions)
    GET  /provisions?citation=...      source text of a provision (for clickable citations)
    POST /documents                    model card or compliance report as Markdown

The agent and its models are loaded once at startup and shared by all
requests. The agent is synchronous, so FastAPI runs ``classify`` in its
thread pool (a plain ``def`` endpoint) and the server stays responsive.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from copilot.agent.graph import Copilot
from copilot.agent.llm import LLMError, RateLimitError
from copilot.agent.schemas import AgentResult, Language, Passage
from copilot.backend import passages_for
from copilot.documents import render

MAX_DESCRIPTION_CHARS = 4_000  # keeps one request inside the free-tier token budget


class ClassifyRequest(BaseModel):
    description: str = Field(min_length=10, max_length=MAX_DESCRIPTION_CHARS)
    language: Language = "en"
    answers: dict[str, str] = Field(default_factory=dict)
    allow_assumptions: bool = False


class ProvisionResponse(BaseModel):
    citation: str
    passages: list[Passage]


class DocumentRequest(BaseModel):
    kind: Literal["model_card", "report"]
    description: str
    result: AgentResult


class DocumentResponse(BaseModel):
    kind: str
    markdown: str


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
    # Tests set app.state.copilot themselves before startup.
    if getattr(app.state, "copilot", None) is None:
        app.state.copilot = Copilot.from_settings()
    yield


app = FastAPI(
    title="EU AI Act Compliance Copilot",
    version="0.1.0",
    description="Risk-tier classification under the EU AI Act with verified citations.",
    lifespan=lifespan,
)


def get_copilot(request: Request) -> Copilot:
    return request.app.state.copilot


@app.get("/health")
def health(copilot: Copilot = Depends(get_copilot)) -> dict:
    return {"status": "ok", "model": copilot.settings.llm_model}


@app.post("/classify", response_model=AgentResult)
def classify(body: ClassifyRequest, copilot: Copilot = Depends(get_copilot)) -> AgentResult:
    try:
        return copilot.run(body.description, body.language, body.answers, body.allow_assumptions)
    except RateLimitError as err:
        raise HTTPException(429, f"The free LLM quota is used up for now. {err}") from err
    except LLMError as err:
        raise HTTPException(503, f"The language model is unavailable: {err}") from err


@app.get("/provisions", response_model=ProvisionResponse)
def provisions(citation: str, copilot: Copilot = Depends(get_copilot)) -> ProvisionResponse:
    chunks = copilot.nodes.retriever.get(citation)
    if not chunks:
        raise HTTPException(404, f"No provision '{citation}' in the AI Act.")
    return ProvisionResponse(citation=citation, passages=passages_for(chunks))


@app.post("/documents", response_model=DocumentResponse)
def documents(body: DocumentRequest, copilot: Copilot = Depends(get_copilot)) -> DocumentResponse:
    try:
        markdown = render(body.kind, body.result, body.description, copilot.settings.llm_model)
    except ValueError as err:
        raise HTTPException(422, str(err)) from err
    return DocumentResponse(kind=body.kind, markdown=markdown)
