"""Language-model access: a thin client plus validated JSON output.

``OpenAICompatibleClient`` talks to any server that implements the
OpenAI chat-completions API (Groq, OpenRouter, Ollama, vLLM, ...), using
only the standard library. The provider is therefore a configuration
value, not a code dependency.

``complete_json`` is what the agent actually calls: it asks for JSON,
validates the answer against a Pydantic model and, if validation fails,
gives the model one chance to repair its answer.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": ...}
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The language model could not be reached or gave an unusable answer."""


class RateLimitError(LLMError):
    """A long rate limit (e.g. the daily token quota) was hit: try again later."""


# Waits longer than this are not slept through: the call fails with
# RateLimitError so a batch job can save its progress and stop.
MAX_WAIT_SECONDS = 120.0


class LLM(Protocol):
    """Minimal interface the agent needs; tests implement it with a fake."""

    def chat(self, messages: list[Message]) -> str: ...


class OpenAICompatibleClient:
    """Chat-completions client with retry handling for free-tier rate limits."""

    # Sent when supported; dropped automatically if the server rejects them.
    _OPTIONAL = ("response_format", "reasoning_effort")

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        reasoning_effort: str = "",
        timeout: float = 120.0,
        max_retries: int = 6,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not api_key:
            raise LLMError(
                "No API key. Copy .env.example to .env and set GROQ_API_KEY."
            )
        self.model = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self._reasoning_effort = reasoning_effort
        self._timeout = timeout
        self._max_retries = max_retries
        self._sleep = sleep  # injectable so tests do not really wait
        self._use_optional = True
        # Running totals, reported in the evaluation (Stage 3).
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def _payload(self, messages: list[Message]) -> dict:
        payload: dict = {"model": self.model, "messages": messages, "temperature": 0}
        if self._use_optional:
            payload["response_format"] = {"type": "json_object"}
            if self._reasoning_effort:
                payload["reasoning_effort"] = self._reasoning_effort
        return payload

    def _post(self, payload: dict) -> dict:
        request = urllib.request.Request(
            self._url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                # Some API gateways reject Python's default user agent.
                "User-Agent": "ai-act-copilot/0.1",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def chat(self, messages: list[Message]) -> str:
        """Send a conversation and return the assistant's reply text.

        Retries on rate limits (HTTP 429, waiting as long as the server
        asks) and on temporary server errors (5xx, exponential backoff).
        """
        for attempt in range(self._max_retries + 1):
            try:
                data = self._post(self._payload(messages))
            except urllib.error.HTTPError as err:
                body = err.read().decode("utf-8", errors="replace")[:500]
                if err.code in (401, 403):
                    raise LLMError(f"API key rejected (HTTP {err.code}): {body}") from err
                if err.code == 400 and self._use_optional:
                    # Model/provider does not know an optional parameter.
                    log.info("Retrying without optional parameters: %s", body)
                    self._use_optional = False
                    continue
                retryable = err.code == 429 or err.code >= 500
                if not retryable or attempt == self._max_retries:
                    raise LLMError(f"LLM request failed (HTTP {err.code}): {body}") from err
                requested = _parse_seconds(err.headers.get("retry-after"))
                if err.code == 429 and (
                    "per day" in body.lower() or (requested or 0) > MAX_WAIT_SECONDS
                ):
                    raise RateLimitError(f"Rate limit reached: {body}") from err
                wait = self._wait_seconds(err.headers.get("retry-after"), attempt)
                log.warning("HTTP %s from LLM, waiting %.0fs ...", err.code, wait)
                self._sleep(wait)
                continue
            except (urllib.error.URLError, TimeoutError) as err:
                if attempt == self._max_retries:
                    raise LLMError(f"Could not reach the LLM: {err}") from err
                self._sleep(self._wait_seconds(None, attempt))
                continue

            usage = data.get("usage") or {}
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
            self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
            content = data["choices"][0]["message"].get("content")
            if content:
                return content
            raise LLMError("The LLM returned an empty message.")
        raise LLMError("LLM request failed after retries.")

    @staticmethod
    def _wait_seconds(retry_after: str | None, attempt: int) -> float:
        """Server-provided wait if present, else 2, 4, 8 ... seconds (max 65)."""
        try:
            return min(float(retry_after) + 1.0, 65.0)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return min(2.0 ** (attempt + 1), 65.0)


def _parse_seconds(value: str | None) -> float | None:
    """Parse a Retry-After header given in seconds; None if absent/unparseable."""
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def extract_json(text: str) -> dict:
    """Pull the JSON object out of a model reply.

    Models sometimes wrap JSON in ```json fences or add a sentence around
    it, so we take everything from the first "{" to the last "}".
    """
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("JSON is not an object")
    return parsed


def complete_json(llm: LLM, system: str, user: str, schema: type[T]) -> T:
    """Ask for JSON matching ``schema``; validate; repair once if needed."""
    messages: list[Message] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    reply = llm.chat(messages)
    try:
        return schema.model_validate(extract_json(reply))
    except (ValueError, ValidationError) as first_error:
        log.info("Invalid JSON from LLM, asking for a repair: %s", first_error)
        messages += [
            {"role": "assistant", "content": reply},
            {
                "role": "user",
                "content": (
                    f"Your reply was not valid for the required JSON format: "
                    f"{str(first_error)[:400]}\nReply again with corrected JSON only."
                ),
            },
        ]
        try:
            return schema.model_validate(extract_json(llm.chat(messages)))
        except (ValueError, ValidationError) as second_error:
            raise LLMError(f"LLM did not return valid JSON: {second_error}") from second_error
