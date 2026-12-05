"""Prompt templates. Kept apart from the logic so they can be read and
tuned in one place.

Shared rules in every prompt:
  * use only the provisions supplied in the prompt,
  * cite by the exact label in square brackets,
  * back each citation with a short verbatim quote (checked afterwards by
    ``verify.py``; an unverifiable "yes" is discarded),
  * answer in JSON only.
"""

from __future__ import annotations

from typing import Sequence

from copilot.agent.schemas import StepName, SystemFacts
from copilot.ingest.models import Chunk

SYSTEM = """You are a careful analyst of the EU Artificial Intelligence Act.
Rules:
- Base every conclusion ONLY on the provisions given in the user message. Do not use outside knowledge of the Act.
- Cite provisions by the exact label shown in square brackets, e.g. "Article 5(1)(a)".
- Each citation needs a "quote": at most 25 words copied word-for-word from that provision, in the original English.
- If the provisions do not clearly support a conclusion, answer "no" or "unclear" rather than stretching them.
- Write the "reasoning" field in {language}, in 2-4 plain sentences. Keep quotes in English.
- Reply with one JSON object and nothing else."""

EXTRACT = """Extract facts about an AI system from the description below.
Leave a field null (or the list empty) if the description does not state it. Never guess.

Fields:
- "summary": one or two neutral sentences in ENGLISH restating what the system does (always fill this in)
- "purpose": what the system is for and what its output is used to decide or do
- "sector": domain, e.g. HR, banking, education, healthcare, law enforcement, retail
- "users": who operates the system
- "affected_persons": whose data it processes or who is affected by its output
- "data": list of the kinds of data it processes
- "autonomy": whether outputs are applied automatically or reviewed by a person
- "actor": what the organisation describing the system does with it (develops it / uses it / imports it / resells it)
- "questions": if "purpose", "affected_persons" or "actor" is null, one short question per missing item, written in {language}; otherwise an empty list

Description:
\"\"\"{description}\"\"\"
{answers}
Reply with JSON: {{"summary": "...", "purpose": null, "sector": null, "users": null, "affected_persons": null, "data": [], "autonomy": null, "actor": null, "questions": []}}"""

# What each check has to decide, and how to read its provisions.
STEP_TASKS: dict[StepName, str] = {
    "prohibited": """TASK: Decide whether the system is a PROHIBITED AI practice under Article 5(1).
- Answer "yes" only if the system as described clearly meets ALL elements of at least one point, including its conditions and exceptions. A related topic is not enough: for example, emotion recognition is prohibited only in the workplace and in education institutions.
- Social scoring (point (c)) means scoring people over a period of time based on their social behaviour or personal characteristics, where the score leads to unjustified or disproportionate detrimental treatment, or to treatment in contexts unrelated to where the data came from. Assessing people for one specific decision, such as hiring, credit, insurance, admission or benefits, is not social scoring: such uses are covered by the high-risk rules instead.
- Your quote must include the words that establish each element you rely on. Do not leave out conditions with "...".
- Answer "no" if no point is met. Answer "unclear" if a point might be met but a required fact is missing.""",
    "high_risk": """TASK: Decide whether the system is HIGH-RISK under Article 6.
- Route A, Article 6(1): the system is a safety component of a product (or is itself a product) covered by the Union harmonisation legislation listed in Annex I AND that product requires third-party conformity assessment.
- Route B, Article 6(2): the system's use is listed in one of the areas of Annex III.
- Then apply Article 6(3): an Annex III system is NOT high-risk if it only performs a narrow procedural task, improves a completed human activity, detects decision patterns without replacing human assessment, or does a preparatory task. This exemption never applies if the system profiles natural persons.
- Answer "yes" if Route A or Route B is met and the Article 6(3) exemption does not apply.
- If Annex III is matched but the exemption applies, answer "no" and set "exemption_6_3" to true.""",
    "transparency": """TASK: Decide whether a TRANSPARENCY obligation of Article 50 applies. This is independent of the high-risk question.
- Article 50(1): the system interacts directly with natural persons (e.g. chatbots, voice assistants).
- Article 50(2): it generates synthetic audio, image, video or text.
- Article 50(3): it performs emotion recognition or biometric categorisation.
- Article 50(4): it creates deep fakes, or text published to inform the public on matters of public interest.
- Answer "yes" if at least one paragraph applies and cite every paragraph that applies.""",
}

STEP = """{task}

AI SYSTEM
{facts}

PROVISIONS
{provisions}

Reply with JSON:
{{"applies": "yes" | "no" | "unclear", "reasoning": "...", "confidence": "high" | "medium" | "low", "evidence": [{{"citation": "<label>", "quote": "<verbatim, max 25 words>"}}], "exemption_6_3": false}}
For "yes", "evidence" must contain at least one provision that creates the classification. For "no", it may be empty."""

ROLE = """TASK: Determine the ROLE of the organisation describing the system, using the definitions below.
- provider: develops the system (or has it developed) and places it on the market or puts it into service under its own name.
- deployer: uses the system under its own authority in a professional activity.
- importer: EU-based and places on the market a system bearing the name of a company established outside the EU.
- distributor: makes the system available on the market without being its provider or importer.
- Under Article 25(1), a deployer, importer or distributor who puts its own name on a high-risk system or substantially modifies it counts as provider.
- Answer "unclear" if the description does not say what the organisation does with the system.

AI SYSTEM
{facts}

PROVISIONS
{provisions}

Reply with JSON:
{{"role": "provider" | "deployer" | "importer" | "distributor" | "unclear", "reasoning": "...", "confidence": "high" | "medium" | "low", "evidence": [{{"citation": "<label>", "quote": "<verbatim, max 25 words>"}}]}}"""


LANGUAGE_NAMES = {"en": "English", "de": "German"}


def system_prompt(language: str) -> str:
    """System message; ``language`` decides the language of the reasoning."""
    return SYSTEM.format(language=LANGUAGE_NAMES.get(language, "English"))


def format_facts(facts: SystemFacts) -> str:
    """Render the extracted facts as a short block for the prompt."""
    rows = [
        ("Summary", facts.summary),
        ("Purpose", facts.purpose),
        ("Sector", facts.sector),
        ("Operated by", facts.users),
        ("Affected persons", facts.affected_persons),
        ("Data", ", ".join(facts.data) or None),
        ("Human review of outputs", facts.autonomy),
        ("Organisation's part", facts.actor),
    ]
    return "\n".join(f"- {name}: {value or 'not stated'}" for name, value in rows)


def format_provisions(chunks: Sequence[Chunk]) -> str:
    """Render passages as '[label] text', the label being the citation."""
    blocks = []
    for chunk in chunks:
        context = f"{chunk.context}\n" if chunk.context else ""
        blocks.append(f"[{chunk.citation}] {chunk.title or ''}\n{context}{chunk.text}")
    return "\n\n".join(blocks)


def format_answers(answers: dict[str, str] | None) -> str:
    """Render follow-up questions and the user's answers, if any."""
    if not answers:
        return ""
    pairs = "\n".join(f"Q: {q}\nA: {a}" for q, a in answers.items() if a.strip())
    return f"\nAdditional information from the user:\n{pairs}\n" if pairs else ""
