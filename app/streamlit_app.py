"""Streamlit frontend for the EU AI Act Compliance Copilot.

Run (two processes, the normal setup):
    uvicorn copilot.api.app:app --port 8000
    COPILOT_API_URL=http://localhost:8000 streamlit run app/streamlit_app.py

Run (one process, e.g. on a Hugging Face Space):
    streamlit run app/streamlit_app.py

Streamlit re-runs this whole script on every interaction, so everything
that must survive a click (the description, the result, the answers) is
kept in ``st.session_state``.
"""

from __future__ import annotations

import streamlit as st
import theme

from copilot.agent.schemas import AgentResult, Evidence, Passage, StepResult
from copilot.backend import Backend, BackendError, make_backend
from copilot.documents import filename
from copilot.i18n import t

st.set_page_config(page_title="EU AI Act Compliance Copilot", page_icon="⚖️", layout="centered")
st.markdown(theme.CSS, unsafe_allow_html=True)

LANGUAGES = {"en": "EN", "de": "DE"}
LANG = "en"  # set at the top of main() from the language switch

# Colour of a citation's verification status (Streamlit markdown colours).
STATUS_COLOURS = {
    "verified": "green",
    "quote_mismatch": "orange",
    "not_in_context": "red",
    "unknown_citation": "red",
}

EXAMPLES_DE = {
    "Bewerberauswahl (Betreiber)": "Unsere Personalabteilung nutzt eine gekaufte Software, die eingehende Lebensläufe bewertet und die Bewerber mit der niedrigsten Punktzahl automatisch ablehnt.",
    "Kundenservice-Chatbot (Anbieter)": "Wir entwickeln einen Chatbot für unseren Onlineshop, der Fragen von Kundinnen und Kunden zu Bestellungen und Rücksendungen beantwortet.",
    "Emotionserkennung am Arbeitsplatz": "Wir nutzen in unserem Callcenter ein KI-Tool eines Anbieters, das an den Stimmen der Beschäftigten erkennt, ob sie gestresst oder verärgert sind; die Werte fließen in Leistungsbeurteilungen ein.",
    "Betrugserkennung (Grenzfall)": "Unsere Bank nutzt ein KI-System eines Anbieters, das verdächtige Kartenzahlungen markiert, damit unser Betrugsteam sie prüfen kann.",
    "Vage Beschreibung": "Eine KI, die Gesichter analysiert.",
}

EXAMPLES = {
    "CV screening (deployer)": "Our HR department uses software bought from a vendor that ranks incoming CVs and automatically rejects the lowest-scoring applicants.",
    "Customer chatbot (provider)": "We develop a customer-service chatbot for our online shop that answers customers' questions about their orders and returns.",
    "Emotion recognition at work": "We use a vendor's AI tool in our call centre that analyses employees' voices to infer whether they are stressed or angry, and the scores feed into performance reviews.",
    "Fraud detection (edge case)": "Our bank uses a vendor's AI system that flags card transactions that look like financial fraud so that our fraud team can review them.",
    "Vague description": "An AI that analyses faces.",
}


# --------------------------------------------------------------------------
# Backend and cached lookups
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models…")
def get_backend() -> Backend:
    """Created once per server process and shared by all sessions."""
    return make_backend()


@st.cache_data(show_spinner=False)
def provision(citation: str) -> list[dict]:
    """Source text for a citation (cached: the Act does not change)."""
    return [p.model_dump() for p in get_backend().provision(citation)]


@st.cache_data(show_spinner=False)
def document(kind: str, result_json: str, description: str) -> str:
    result = AgentResult.model_validate_json(result_json)
    return get_backend().document(kind, result, description)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# State helpers
# --------------------------------------------------------------------------
def init_state() -> None:
    st.session_state.setdefault("description", "")
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("submitted", "")  # description the result belongs to
    st.session_state.setdefault("error", None)


def use_example(text: str) -> None:
    st.session_state.description = text
    st.session_state.result = None


def reset() -> None:
    st.session_state.description = ""
    st.session_state.result = None


def analyse(answers: dict[str, str] | None = None, allow_assumptions: bool = False) -> None:
    description = st.session_state.submitted
    lang = st.session_state.get("lang", "en")  # read directly: also safe inside callbacks
    st.session_state.error = None
    try:
        with st.spinner(t("ui.running", lang)):
            st.session_state.result = get_backend().classify(
                description, lang, answers=answers, allow_assumptions=allow_assumptions
            )
    except BackendError as err:
        # Kept in session state so the message survives st.rerun().
        st.session_state.result = None
        st.session_state.error = t("ui.quota", lang) if err.quota else t("ui.error", lang, error=err)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def show_passages(passages: list[Passage] | list[dict]) -> None:
    for item in passages:
        p = item if isinstance(item, Passage) else Passage.model_validate(item)
        page = t("ui.page", LANG, start=p.page_start, end=p.page_end)
        st.markdown(theme.law(p.text, p.context, page), unsafe_allow_html=True)


def show_evidence(e: Evidence, result: AgentResult) -> None:
    """A citation that opens onto its quote and the full source passage."""
    label = f"**{e.citation}** :{STATUS_COLOURS[e.status]}[{t('status.' + e.status, LANG)}]"
    with st.expander(label):
        st.markdown(theme.quote(e.quote), unsafe_allow_html=True)
        kept = [p for p in result.passages if p.citation == e.citation]
        show_passages(kept or provision(e.citation))


def show_step(number: int, step: StepResult, result: AgentResult) -> None:
    """One node of the reasoning timeline (the container key draws the line)."""
    last = number == len(result.trace)
    with st.container(key=f"step-{number}{'-last' if last else ''}"):
        st.markdown(theme.step_header(number, step, result, LANG), unsafe_allow_html=True)
        for e in step.evidence:
            show_evidence(e, result)
        if step.rejected:
            removed = ", ".join(f"~~{e.citation}~~ ({t('status.' + e.status, LANG)})" for e in step.rejected)
            st.caption(f"{t('ui.removed', LANG)}: {removed}")
        for note in step.notes:
            st.caption(note)
        with st.popover(t("ui.retrieved", LANG)):
            st.write(", ".join(step.retrieved))
            for query in step.queries:
                st.caption(f"search: {query}")


def show_checklist(result: AgentResult) -> None:
    mine = [o for o in result.obligations if o.applies_to_you]
    others = [o for o in result.obligations if not o.applies_to_you]
    done = 0
    for o in mine:
        # Key includes the result's tier and role, so a new analysis starts unticked.
        key = f"check-{result.tier}-{result.role}-{o.id}"
        done += st.checkbox(f"{o.text} ({o.citation})", key=key)
    if mine:
        st.progress(done / len(mine), text=t("ui.progress", LANG, done=done, total=len(mine)))
    if others:
        with st.expander(t("ui.other_roles", LANG, n=len(others))):
            for o in others:
                st.markdown(f"- {o.text} ({o.citation}, {t('role.' + o.addressee, LANG)})")


def show_facts(result: AgentResult) -> None:
    facts = result.facts
    assert facts is not None
    rows = {
        t("card.summary", LANG): facts.summary,
        t("card.purpose", LANG): facts.purpose,
        t("card.sector", LANG): facts.sector,
        t("card.users", LANG): facts.users,
        t("card.affected", LANG): facts.affected_persons,
        t("card.data", LANG): ", ".join(facts.data) or None,
        t("card.oversight", LANG): facts.autonomy,
    }
    st.markdown(theme.facts(rows, t("ui.missing", LANG)), unsafe_allow_html=True)


def show_result(result: AgentResult) -> None:
    if result.language != LANG:
        st.info(t("ui.other_language", LANG))
        if st.button(t("ui.rerun", LANG)):
            analyse()
            st.rerun()

    st.markdown(theme.verdict(result, LANG), unsafe_allow_html=True)

    # Real warnings get a box; the standing disclaimer goes in the footnote.
    disclaimer = t("warn.not_legal_advice", result.language)
    for warning in result.warnings:
        if warning != disclaimer:
            st.warning(warning)

    trace, checklist, sources, facts = st.tabs(
        [t("ui.tab_trace", LANG), t("ui.tab_checklist", LANG), t("ui.tab_sources", LANG), t("ui.tab_facts", LANG)]
    )
    citation_note = t("ui.citation_note", LANG)  # only set in German: quotes stay in English
    with trace:
        if citation_note:
            st.markdown(theme.note(citation_note), unsafe_allow_html=True)
        for number, step in enumerate(result.trace, start=1):
            show_step(number, step, result)
    with checklist:
        show_checklist(result)
    with sources:
        if citation_note:
            st.markdown(theme.note(citation_note), unsafe_allow_html=True)
        if not result.passages:
            st.info(t("ui.no_sources", LANG))
        for p in result.passages:
            with st.expander(p.header):
                show_passages([p])
    with facts:
        show_facts(result)

    st.divider()
    description = st.session_state.submitted
    result_json = result.model_dump_json()
    col1, col2, col3 = st.columns(3)
    for column, kind, label in [
        (col1, "model_card", "ui.download_card"),
        (col2, "report", "ui.download_report"),
    ]:
        column.download_button(
            t(label, LANG),
            data=document(kind, result_json, description),
            file_name=filename(kind, LANG),  # type: ignore[arg-type]
            mime="text/markdown",
        )
    col3.button(t("ui.new", LANG), on_click=reset)
    st.markdown(theme.footnote(t("warn.not_legal_advice", LANG)), unsafe_allow_html=True)


def show_questions(result: AgentResult) -> None:
    st.info(t("ui.questions_intro", LANG))
    with st.form("questions"):
        answers = {q: st.text_input(q, key=f"answer-{i}") for i, q in enumerate(result.questions)}
        go = st.form_submit_button(t("ui.continue", LANG), type="primary")
    if go:
        analyse(answers=answers)
        st.rerun()
    if st.button(t("ui.skip", LANG)):
        analyse(allow_assumptions=True)
        st.rerun()


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
def main() -> None:
    global LANG
    init_state()

    # Language switch, top right. Changing it re-runs the script, and every
    # label is looked up again in the translations table: switching is instant.
    _, lang_col = st.columns([5, 1])
    with lang_col:
        LANG = st.radio(
            "Language / Sprache",
            options=list(LANGUAGES),
            format_func=LANGUAGES.get,
            horizontal=True,
            key="lang",
            label_visibility="collapsed",
        )
    st.markdown(theme.masthead(LANG), unsafe_allow_html=True)

    with st.sidebar:
        st.subheader(t("ui.examples", LANG))
        for name, text in (EXAMPLES_DE if LANG == "de" else EXAMPLES).items():
            st.button(name, on_click=use_example, args=(text,))
        st.subheader(t("ui.how_title", LANG))
        st.markdown(t("ui.how", LANG))
        st.caption(t("ui.model", LANG, model=get_backend().model))
        st.caption(t("warn.not_legal_advice", LANG))

    st.text_area(t("ui.input_label", LANG), key="description", height=130, help=t("ui.input_help", LANG))

    if st.button(t("ui.analyse", LANG), type="primary"):
        if len(st.session_state.description.strip()) < 10:
            st.warning(t("ui.too_short", LANG))
        else:
            st.session_state.submitted = st.session_state.description.strip()
            analyse()

    if st.session_state.error:
        st.error(st.session_state.error)
    result: AgentResult | None = st.session_state.result
    if result is not None:
        if result.status == "needs_clarification":
            show_questions(result)
        else:
            show_result(result)


main()
