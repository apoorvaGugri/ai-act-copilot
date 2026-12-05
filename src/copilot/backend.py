"""One interface for the UI, two implementations.

  * ``HttpBackend``  calls the FastAPI service (src/copilot/api/app.py).
    Used when ``COPILOT_API_URL`` is set: the normal two-process setup.
  * ``LocalBackend`` runs the agent inside the Streamlit process.
    Used when no API URL is set: a single process, which is the simplest
    way to run on a Hugging Face Space.

The Streamlit app only sees the ``Backend`` protocol, so it behaves the
same either way, and the API and the app cannot drift apart.
"""

from __future__ import annotations

import os
from typing import Protocol

from copilot.agent.schemas import AgentResult, Language, Passage
from copilot.documents import DocumentKind


class BackendError(RuntimeError):
    """The analysis failed; the message is safe to show to the user."""

    def __init__(self, message: str, quota: bool = False):
        super().__init__(message)
        self.quota = quota  # True if the free LLM quota is used up


class Backend(Protocol):
    model: str

    def classify(
        self,
        description: str,
        language: Language,
        answers: dict[str, str] | None = None,
        allow_assumptions: bool = False,
    ) -> AgentResult: ...

    def provision(self, citation: str) -> list[Passage]: ...

    def document(self, kind: DocumentKind, result: AgentResult, description: str) -> str: ...


class LocalBackend:
    """Agent in-process. Heavy: loads the embedding and reranker models."""

    def __init__(self) -> None:
        from copilot.agent.graph import Copilot  # imported here: slow (torch)

        self._copilot = Copilot.from_settings()
        self.model = self._copilot.settings.llm_model

    def classify(self, description, language, answers=None, allow_assumptions=False):  # type: ignore[no-untyped-def]
        from copilot.agent.llm import LLMError, RateLimitError

        try:
            return self._copilot.run(description, language, answers, allow_assumptions)
        except RateLimitError as err:
            raise BackendError(str(err), quota=True) from err
        except LLMError as err:
            raise BackendError(str(err)) from err

    def provision(self, citation: str) -> list[Passage]:
        return passages_for(self._copilot.nodes.retriever.get(citation))

    def document(self, kind: DocumentKind, result: AgentResult, description: str) -> str:
        from copilot.documents import render

        return render(kind, result, description, self.model)


class HttpBackend:
    """Thin client for the FastAPI service."""

    def __init__(self, base_url: str, timeout: float = 600.0):
        import requests  # a dependency of the app only

        self._requests = requests
        self._url = base_url.rstrip("/")
        self._timeout = timeout  # a run can wait on free-tier rate limits
        self.model = self._get("/health").get("model", "")

    def _get(self, path: str, **params: str) -> dict:
        return self._call("get", path, params=params)

    def _call(self, method: str, path: str, **kwargs) -> dict:  # type: ignore[no-untyped-def]
        try:
            response = getattr(self._requests, method)(
                self._url + path, timeout=self._timeout, **kwargs
            )
        except self._requests.RequestException as err:
            raise BackendError(f"Cannot reach the API at {self._url}: {err}") from err
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise BackendError(
                f"API error {response.status_code}: {detail}", quota=response.status_code == 429
            )
        return response.json()

    def classify(self, description, language, answers=None, allow_assumptions=False):  # type: ignore[no-untyped-def]
        body = {
            "description": description,
            "language": language,
            "answers": answers or {},
            "allow_assumptions": allow_assumptions,
        }
        return AgentResult.model_validate(self._call("post", "/classify", json=body))

    def provision(self, citation: str) -> list[Passage]:
        data = self._get("/provisions", citation=citation)
        return [Passage.model_validate(p) for p in data["passages"]]

    def document(self, kind: DocumentKind, result: AgentResult, description: str) -> str:
        body = {"kind": kind, "description": description, "result": result.model_dump()}
        return self._call("post", "/documents", json=body)["markdown"]


def passages_for(chunks) -> list[Passage]:  # type: ignore[no-untyped-def]
    """Chunks -> display passages."""
    return [
        Passage(
            citation=c.citation,
            header=c.header,
            text=c.text,
            context=c.context,
            page_start=c.page_start,
            page_end=c.page_end,
        )
        for c in chunks
    ]


def make_backend() -> Backend:
    """HTTP if ``COPILOT_API_URL`` is set, otherwise in-process."""
    url = os.environ.get("COPILOT_API_URL", "").strip()
    return HttpBackend(url) if url else LocalBackend()
