"""Visual identity of the app: one stylesheet and a few HTML builders.

Design idea: the page is built around the AI Act's own best-known image,
the risk pyramid. The verdict lights up one band of it; everything else
stays quiet, in navy "registry ink" on cool paper. Law is set in a serif
(Newsreader), the interface in a grotesque (Schibsted Grotesk), so legal
text and app text are never confused.

Fonts come from Bunny Fonts, a GDPR-friendly mirror of Google Fonts: a
German court ruled in 2022 that embedding fonts from Google's servers can
breach the GDPR, which would be an odd look for a compliance tool.

All text that comes from the model or the user is HTML-escaped before it
is put into markup (``esc``), so a description cannot inject HTML.
"""

from __future__ import annotations

import html

from copilot.agent.schemas import AgentResult, StepResult
from copilot.i18n import t

# Pyramid order, top to bottom.
TIERS = ("prohibited", "high_risk", "limited_risk", "minimal_risk")

# The colour a "yes" takes in each check: the ink of the tier it leads to.
STEP_INK = {"prohibited": "prohibited", "high_risk": "high", "transparency": "limited"}

FONTS = (
    "https://fonts.bunny.net/css?family="
    "newsreader:400,500,600,400i|schibsted-grotesk:400,500,600,700&display=swap"
)


def esc(text: object) -> str:
    """Escape model or user text for safe use inside HTML."""
    return html.escape(str(text), quote=True)


CSS = f"""
<style>
@import url('{FONTS}');

:root {{
  --paper: #F4F6FA;
  --paper-2: #E7ECF4;
  --ink: #18233F;
  --ink-soft: #4C5775;
  --rule: #C6CFDF;
  --line: #8E9AB5;  /* timeline: darker than --rule so it reads on paper */
  --prohibited: #A3132A;
  --high: #B4570A;
  --limited: #2A62B8;
  --minimal: #2F7A4D;
  --serif: 'Newsreader', Georgia, 'Times New Roman', serif;
  --sans: 'Schibsted Grotesk', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}

/* ---- Base ------------------------------------------------------------ */
/* Everything inherits the sans; Streamlit's own widgets set a font, so
   they are overridden explicitly. Serif rules below are prefixed with
   .stApp so they outrank these (same specificity, later in the file). */
.stApp {{ background: var(--paper); color: var(--ink); font-family: var(--sans); }}
.stApp p, .stApp li, .stApp label, .stApp textarea, .stApp input,
.stApp button p, .stApp [data-testid="stMarkdownContainer"] {{
  font-family: var(--sans);
}}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
  font-family: var(--serif);
  color: var(--ink);
  letter-spacing: -0.01em;
}}
[data-testid="stMainBlockContainer"], .block-container {{
  max-width: 920px;
  padding-top: 2.25rem;
}}
.stApp textarea {{ font-size: 1.02rem; line-height: 1.55; }}
.stApp *:focus-visible {{ outline: 2px solid var(--limited); outline-offset: 2px; }}

/* ---- Masthead -------------------------------------------------------- */
.stApp .masthead h1 {{
  font-size: clamp(2rem, 4.2vw, 2.9rem);
  font-weight: 500;
  line-height: 1.05;
  margin: 0 0 0.6rem;
  padding: 0;
}}
.stApp .masthead p {{
  max-width: 62ch;
  color: var(--ink-soft);
  font-size: 1.05rem;
  line-height: 1.55;
  margin: 0 0 0.5rem;
}}

/* ---- Verdict: the risk pyramid --------------------------------------- */
.verdict {{
  display: grid;
  grid-template-columns: minmax(220px, 280px) 1fr;
  gap: 2.25rem;
  align-items: center;
  margin: 1.75rem 0 1.5rem;
  padding: 1.75rem 0;
  border-top: 1px solid var(--rule);
  border-bottom: 1px solid var(--rule);
}}
.pyramid {{ display: grid; gap: 5px; }}
.band {{
  height: 46px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--paper-2);
  color: var(--ink-soft);
  font: 500 0.82rem/1 var(--sans);
}}
/* Four trapezoids that together form one pyramid (top width 25 %, base 100 %). */
.band:nth-child(1) {{ clip-path: polygon(37.5% 0, 62.5% 0, 71.9% 100%, 28.1% 100%); }}
.band:nth-child(2) {{ clip-path: polygon(28.1% 0, 71.9% 0, 81.25% 100%, 18.75% 100%); }}
.band:nth-child(3) {{ clip-path: polygon(18.75% 0, 81.25% 0, 90.6% 100%, 9.4% 100%); }}
.band:nth-child(4) {{ clip-path: polygon(9.4% 0, 90.6% 0, 100% 100%, 0 100%); }}
.band.on {{
  background: var(--tier);
  color: #fff;
  font-weight: 600;
  animation: light-up 700ms ease-out 150ms both;
}}
@keyframes light-up {{
  from {{ background: var(--paper-2); color: var(--ink-soft); }}
  to   {{ background: var(--tier); color: #fff; }}
}}
.stApp .verdict-tier {{
  font: 500 clamp(2.4rem, 6vw, 3.6rem)/1 var(--serif);
  color: var(--tier);
  margin: 0 0 0.75rem;
  padding: 0;
}}
.stApp .verdict-role {{ font-size: 1.15rem; margin: 0 0 1.1rem; color: var(--ink); }}
.meter {{
  width: min(260px, 100%);
  height: 6px;
  background: var(--paper-2);
  border-radius: 3px;
  overflow: hidden;
}}
.meter span {{ display: block; height: 100%; background: var(--ink); border-radius: 3px; }}
.stApp .meter-label {{ font-size: 0.88rem; color: var(--ink-soft); margin: 0.4rem 0 0; }}

/* ---- Reasoning timeline ---------------------------------------------- */
[class*="st-key-step-"] {{
  position: relative;
  border-left: 2px solid var(--line);
  margin-left: 13px;
  padding: 0 0 1.4rem 1.6rem;
}}
/* No line below the last node. (":last-of-type" can't be used: Streamlit
   wraps every container in its own element, so each one is "last".) */
[class*="st-key-step-"][class*="-last"] {{ border-left-color: transparent; }}
.step-head {{ position: relative; display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.6rem; }}
.step-n {{
  position: absolute;
  left: calc(-1.6rem - 15px);
  top: 0.15rem;
  width: 28px; height: 28px;
  border-radius: 50%;
  background: var(--paper);
  border: 2px solid var(--ink);
  display: grid; place-items: center;
  font: 600 0.8rem/1 var(--sans);
  color: var(--ink);
}}
.step-head h3 {{ font-size: 1.3rem; font-weight: 500; margin: 0; padding: 0; }}
.stApp .step-law {{ color: var(--ink-soft); font-size: 0.9rem; }}
.answer {{
  display: inline-block;
  margin-left: auto;
  padding: 0.18rem 0.65rem;
  border-radius: 999px;
  font: 600 0.82rem/1.3 var(--sans);
  border: 1.5px solid currentColor;
}}
.answer::first-letter {{ text-transform: uppercase; }}
.answer.yes {{ background: var(--ink-color); border-color: var(--ink-color); color: #fff; }}
.answer.no {{ color: var(--minimal); }}
.answer.unclear {{ color: var(--high); border-style: dashed; }}
.answer.role {{ background: var(--ink); border-color: var(--ink); color: #fff; }}
.stApp .step-reason {{ max-width: 68ch; line-height: 1.6; margin: 0.55rem 0 0.7rem; color: var(--ink); }}
.stApp .step-conf {{ color: var(--ink-soft); font-size: 0.85rem; }}

/* ---- Law ------------------------------------------------------------- */
.stApp .quote {{
  font: 400 1.08rem/1.55 var(--serif);
  border-left: 3px solid var(--ink);
  padding: 0.1rem 0 0.1rem 0.9rem;
  margin: 0.2rem 0 0.9rem;
}}
.stApp .law {{ font: 400 1rem/1.65 var(--serif); max-width: 70ch; white-space: pre-line; }}
.stApp .law-context {{ font-style: italic; color: var(--ink-soft); }}
.stApp .law-page {{ font-size: 0.82rem; color: var(--ink-soft); margin-top: 0.4rem; }}
.stApp .note {{ font-size: 0.88rem; color: var(--ink-soft); margin: 0 0 1rem; }}

/* ---- Facts ----------------------------------------------------------- */
.stApp .facts {{ display: grid; grid-template-columns: max-content 1fr; gap: 0.55rem 1.5rem; margin: 0.5rem 0; }}
.stApp .facts dt {{ color: var(--ink-soft); }}
.stApp .facts dd {{ margin: 0; }}
.stApp .facts .missing {{ color: var(--ink-soft); font-style: italic; }}

/* ---- Widgets --------------------------------------------------------- */
.stApp [data-testid="stExpander"] details {{ border-color: var(--rule); background: #fff; }}
/* "Provisions reviewed in this step": a quiet text link, not a button */
[class*="st-key-step-"] [data-testid="stPopover"] button {{
  border: none;
  background: transparent;
  padding: 0;
  min-height: 0;
  color: var(--ink-soft);
}}
[class*="st-key-step-"] [data-testid="stPopover"] button p {{
  font-size: 0.85rem;
  text-decoration: underline;
  text-underline-offset: 3px;
}}
[class*="st-key-step-"] [data-testid="stPopover"] button:hover p {{ color: var(--ink); }}
section[data-testid="stSidebar"] {{ background: var(--paper-2); }}
section[data-testid="stSidebar"] .stButton button {{
  width: 100%;
  justify-content: flex-start;
  text-align: left;
  background: transparent;
  border: 1px solid transparent;
}}
section[data-testid="stSidebar"] .stButton button:hover {{ border-color: var(--rule); background: #fff; }}
.stApp .footnote {{ font-size: 0.85rem; color: var(--ink-soft); margin-top: 2rem; }}

/* ---- Small screens and motion ---------------------------------------- */
@media (max-width: 640px) {{
  .verdict {{ grid-template-columns: 1fr; gap: 1.25rem; }}
  .pyramid {{ max-width: 280px; }}
  .answer {{ margin-left: 0; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .band.on {{ animation: none; }}
}}
</style>
"""


def masthead(lang: str) -> str:
    return (
        f'<header class="masthead"><h1>{esc(t("ui.title", lang))}</h1>'
        f'<p>{esc(t("ui.subtitle", lang))}</p></header>'
    )


def verdict(result: AgentResult, lang: str) -> str:
    """The pyramid with the result's tier lit, plus tier, role and confidence."""
    tier = str(result.tier)
    ink = {"prohibited": "prohibited", "high_risk": "high", "limited_risk": "limited", "minimal_risk": "minimal"}[tier]
    tier_name = t(f"tier.{tier}", lang)
    bands = "".join(
        f'<div class="band{" on" if name == tier else ""}">{esc(t(f"tier.{name}", lang))}</div>'
        for name in TIERS
    )
    role_name = t(f"role.{result.role}", lang)
    if lang == "en":
        role_name = role_name.lower()  # mid-sentence in English; German nouns keep their capital
    role = t("verdict.role", lang, role=role_name) if result.role else t("verdict.role_unknown", lang)
    confidence = result.confidence or 0.0
    return f"""
<section class="verdict" style="--tier: var(--{ink})">
  <div class="pyramid" role="img" aria-label="{esc(t("verdict.pyramid", lang, tier=tier_name))}">{bands}</div>
  <div>
    <h2 class="verdict-tier">{esc(tier_name)}</h2>
    <p class="verdict-role">{esc(role)}</p>
    <div class="meter" aria-hidden="true"><span style="width:{confidence * 100:.0f}%"></span></div>
    <p class="meter-label">{esc(t("verdict.confidence", lang, value=f"{confidence:.2f}"))}</p>
  </div>
</section>"""


def step_header(number: int, step: StepResult, result: AgentResult, lang: str) -> str:
    """Numbered timeline node: title, the article checked, the answer and the reasoning."""
    title, _, law = t(f"step.{step.step}", lang).partition(" (")
    if step.step == "role":
        answer_html = (
            f'<span class="answer role">{esc(t(f"role.{result.role}", lang))}</span>'
            if result.role
            else f'<span class="answer unclear">{esc(t("answer.unclear", lang))}</span>'
        )
    else:
        style = f' style="--ink-color: var(--{STEP_INK[step.step]})"' if step.applies == "yes" else ""
        answer_html = (
            f'<span class="answer {step.applies}"{style}>{esc(t("answer." + step.applies, lang))}</span>'
        )
    confidence = t("verdict.step_conf", lang, level=t(f"conf.{step.confidence}", lang))
    return f"""
<div class="step-head">
  <span class="step-n" aria-hidden="true">{number}</span>
  <h3>{esc(title)}</h3>
  <span class="step-law">{esc(law.rstrip(")"))}</span>
  {answer_html}
</div>
<p class="step-reason">{esc(step.reasoning)} <span class="step-conf">{esc(confidence)}</span></p>"""


def quote(text: str) -> str:
    return f'<p class="quote">{esc(text)}</p>'


def law(text: str, context: str | None, page_note: str) -> str:
    context_html = f'<span class="law-context">{esc(context)}</span>\n' if context else ""
    return f'<div class="law">{context_html}{esc(text)}</div><p class="law-page">{esc(page_note)}</p>'


def facts(rows: dict[str, str | None], missing_label: str) -> str:
    items = "".join(
        f"<dt>{esc(name)}</dt><dd>{esc(value) if value else f'<span class=missing>{esc(missing_label)}</span>'}</dd>"
        for name, value in rows.items()
    )
    return f'<dl class="facts">{items}</dl>'


def note(text: str) -> str:
    return f'<p class="note">{esc(text)}</p>'


def footnote(text: str) -> str:
    return f'<p class="footnote">{esc(text)}</p>'
