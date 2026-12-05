"""Generate the two downloadable documents from an agent result.

  * Model card: a draft in the usual model-card structure, filled with
    the facts the agent extracted and its AI Act classification. Fields
    the description cannot answer are marked "[to be completed]" rather
    than invented.
  * Compliance report: the full result for review or audit: tier, role,
    the reasoning trace with every citation and its verification status,
    the checklist, warnings, and the quoted source passages.

Both are Markdown: readable as plain text, renders on GitHub and in most
editors, and converts to PDF or Word with standard tools (e.g. pandoc).
No model call is made here, so the documents contain nothing beyond what
the verified result already says.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from copilot.agent.schemas import AgentResult, Evidence
from copilot.i18n import t

DocumentKind = Literal["model_card", "report"]


def _value(value: str | list[str] | None, lang: str) -> str:
    if isinstance(value, list):
        value = ", ".join(value)
    return value or f"*{t('doc.not_stated', lang)}*"


def _evidence_line(e: Evidence, lang: str) -> str:
    return f'- **{e.citation}** ({t("status." + e.status, lang)}): "{e.quote}"'


def _header(result: AgentResult, title: str, model: str) -> list[str]:
    lang = result.language
    return [
        f"# {title}",
        "",
        f"_{t('doc.generated', lang, date=date.today().isoformat(), model=model or '–')}_",
        "",
        f"> {t('warn.not_legal_advice', lang)}",
        "",
    ]


def _classification(result: AgentResult) -> list[str]:
    lang = result.language
    basis = sorted({e.citation for s in result.trace if s.step != "role" for e in s.evidence if e.status == "verified"})
    role = t(f"role.{result.role}", lang) if result.role else f"*{t('answer.unclear', lang)}*"
    return [
        f"| {t('card.tier', lang)} | **{t('tier.' + str(result.tier), lang)}** |",
        "|---|---|",
        f"| {t('card.confidence', lang)} | {result.confidence:.2f} |",
        f"| {t('card.role', lang)} | {role} |",
        f"| {t('card.basis', lang)} | {', '.join(basis) or '–'} |",
        "",
    ]  # fmt: skip


def model_card(result: AgentResult, description: str, model: str = "") -> str:
    """Draft model card (Markdown)."""
    _require_complete(result)
    lang = result.language
    facts = result.facts
    assert facts is not None
    todo = f"*{t('doc.todo', lang)}*"
    lines = _header(result, t("card.title", lang), model)
    lines += [f"_{t('doc.draft_note', lang, todo=t('doc.todo', lang))}_", ""]

    lines += [f"## {t('card.details', lang)}", ""]
    for key, value in [
        ("card.version", None),
        ("card.summary", facts.summary),
        ("card.purpose", facts.purpose),
        ("card.sector", facts.sector),
        ("card.users", facts.users),
        ("card.affected", facts.affected_persons),
        ("card.data", facts.data),
        ("card.oversight", facts.autonomy),
    ]:
        shown = todo if key == "card.version" else _value(value, lang)
        lines.append(f"- **{t(key, lang)}:** {shown}")
    lines += ["", f"## {t('card.classification', lang)}", ""]
    lines += _classification(result)

    transparency = [o for o in result.obligations if o.citation.startswith("Article 50")]
    lines += [f"## {t('card.transparency', lang)}", ""]
    lines += [f"- {o.text} ({o.citation})" for o in transparency] or [f"- {todo}"]
    for key in ("card.out_of_scope", "card.performance", "card.limitations", "card.contact"):
        lines += ["", f"## {t(key, lang)}", "", todo]
    return "\n".join(lines) + "\n"


def compliance_report(result: AgentResult, description: str, model: str = "") -> str:
    """Full compliance report (Markdown)."""
    _require_complete(result)
    lang = result.language
    lines = _header(result, t("report.title", lang), model)
    lines += [f"## {t('report.description', lang)}", "", f"> {description.strip()}", ""]
    lines += [f"## {t('report.result', lang)}", ""] + _classification(result)

    lines += [f"## {t('report.trace', lang)}", ""]
    for i, step in enumerate(result.trace, start=1):
        answer = t("answer." + step.applies, lang)
        if step.step == "role":
            answer = t(f"role.{result.role}", lang) if result.role else t("answer.unclear", lang)
        lines += [
            f"### {i}. {t('step.' + step.step, lang)}",
            "",
            f"**{t('report.answer', lang)}:** {answer} ({t('conf.' + step.confidence, lang)})",
            "",
            step.reasoning,
            "",
        ]
        if step.evidence:
            lines += [f"**{t('report.evidence', lang)}:**", ""]
            lines += [_evidence_line(e, lang) for e in step.evidence] + [""]
        if step.rejected:
            lines += [f"**{t('report.removed', lang)}:**", ""]
            lines += [_evidence_line(e, lang) for e in step.rejected] + [""]
        lines += [f"_{note}_" for note in step.notes] + ([""] if step.notes else [])

    mine = [o for o in result.obligations if o.applies_to_you]
    others = [o for o in result.obligations if not o.applies_to_you]
    lines += [f"## {t('report.obligations', lang)}", ""]
    lines += [f"- [ ] {o.text} ({o.citation})" for o in mine] + [""]
    if others:
        lines += [f"## {t('report.other_obligations', lang)}", ""]
        lines += [f"- {o.text} ({o.citation}, {t('role.' + o.addressee, lang) if o.addressee != 'all' else '–'})" for o in others] + [""]  # fmt: skip

    lines += [f"## {t('report.warnings', lang)}", ""]
    lines += [f"- {w}" for w in result.warnings] + [""]

    lines += [f"## {t('report.sources', lang)}", "", f"_{t('doc.english_quotes', lang)}_", ""]
    for p in result.passages:
        body = "\n".join(f"> {row}" for row in ((p.context + "\n" if p.context else "") + p.text).splitlines())
        lines += [f"### {p.header}", "", f"p. {p.page_start}–{p.page_end}", "", body, ""]

    lines += [f"## {t('report.method', lang)}", "", t("report.method_text", lang), ""]
    return "\n".join(lines)


def render(kind: DocumentKind, result: AgentResult, description: str, model: str = "") -> str:
    """Dispatch by document kind."""
    return (model_card if kind == "model_card" else compliance_report)(result, description, model)


def filename(kind: DocumentKind, lang: str) -> str:
    stem = {"model_card": "model-card", "report": "compliance-report"}[kind]
    return f"{stem}-{date.today().isoformat()}-{lang}.md"


def _require_complete(result: AgentResult) -> None:
    if result.status != "complete" or result.facts is None or result.tier is None:
        raise ValueError("Documents need a complete result (answer the follow-up questions first).")
