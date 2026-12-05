"""Legal knowledge that is fixed, not generated: which provisions each
check reads, and which obligations follow from a tier and a role.

Why hard-code this instead of letting the model find it?

  * The decisive lists are short and closed: 8 prohibited practices
    (Article 5(1)), 8 high-risk areas (Annex III), 4 transparency cases
    (Article 50). Loading a whole list by citation guarantees the model
    sees the right provision even when the user's wording ("chatbot")
    shares no vocabulary with the Act ("interact directly with natural
    persons"). Search is used for supporting context instead.
  * Obligations are the part of the output people act on. Taking them
    from a reviewed table, each tied to its article, means the checklist
    cannot contain an invented duty.

Every citation in this file is checked against the parsed Act by a unit
test, so a typo here fails the build.
"""

from __future__ import annotations

from dataclasses import dataclass

from copilot.agent.schemas import Role, StepName, Tier

# --------------------------------------------------------------------------
# Provisions each step always loads (expanded with HybridRetriever.get)
# --------------------------------------------------------------------------
FIXED_PROVISIONS: dict[StepName, list[str]] = {
    "prohibited": ["Article 5(1)"],  # all points (a)-(h)
    "high_risk": ["Article 6(1)", "Article 6(2)", "Article 6(3)", "Annex III"],
    "transparency": ["Article 50(1)", "Article 50(2)", "Article 50(3)", "Article 50(4)"],
    "role": ["Article 3(3)", "Article 3(4)", "Article 3(6)", "Article 3(7)", "Article 25(1)"],
}


def is_decisive(step: StepName, citation: str) -> bool:
    """Can ``citation`` legally carry a "yes" for ``step``?

    A recital or a definition may explain, but only these provisions
    create the classification.
    """
    prefixes = {
        "prohibited": ("Article 5(1)",),
        "high_risk": ("Annex III", "Article 6(1)", "Annex I "),
        "transparency": ("Article 50(",),
        "role": ("Article 3(", "Article 25("),
    }[step]
    return citation.startswith(prefixes)


# --------------------------------------------------------------------------
# Obligations table
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ObligationRule:
    """One duty from the Act.

    Attributes:
        id: stable identifier (used in reports and tests).
        citation: provision that creates the duty.
        addressee: the role the Act puts it on, or "all".
        text: checklist wording per language (falls back to English).
    """

    id: str
    citation: str
    addressee: Role | str
    text: dict[str, str]


def _rule(id: str, citation: str, addressee: str, en: str) -> ObligationRule:
    return ObligationRule(id=id, citation=citation, addressee=addressee, text={"en": en})


# Applies to every AI system in scope, whatever the tier.
GENERAL: list[ObligationRule] = [
    _rule("ai-literacy", "Article 4", "all",
          "Ensure staff who operate or use the system have a sufficient level of AI literacy."),
]  # fmt: skip

PROHIBITED: list[ObligationRule] = [
    _rule("stop", "Article 5(1)", "all",
          "Do not place this system on the EU market, put it into service or use it as described."),
    _rule("fines", "Article 99(3)", "all",
          "Be aware that breaching a prohibition carries the highest fines in the Act "
          "(up to EUR 35 million or 7% of worldwide annual turnover)."),
]  # fmt: skip

HIGH_RISK: list[ObligationRule] = [
    # --- provider: design requirements (Chapter III, Section 2) ---------
    _rule("risk-management", "Article 9(1)", "provider",
          "Establish, document and maintain a risk management system over the whole lifecycle."),
    _rule("data-governance", "Article 10(1)", "provider",
          "Use training, validation and test data that meet the data-governance quality criteria."),
    _rule("technical-documentation", "Article 11(1)", "provider",
          "Draw up the technical documentation (Annex IV) before market placement and keep it current."),
    _rule("logging", "Article 12(1)", "provider",
          "Build in automatic recording of events (logs) over the system's lifetime."),
    _rule("instructions", "Article 13(1)", "provider",
          "Make the system transparent enough for deployers and supply instructions for use."),
    _rule("human-oversight", "Article 14(1)", "provider",
          "Design the system so that people can effectively oversee it while it is in use."),
    _rule("accuracy", "Article 15(1)", "provider",
          "Achieve and declare appropriate levels of accuracy, robustness and cybersecurity."),
    # --- provider: organisational duties (Section 3) --------------------
    _rule("provider-duties", "Article 16", "provider",
          "Run a quality management system, pass the conformity assessment, draw up the EU "
          "declaration of conformity and affix the CE marking before market placement."),
    _rule("registration", "Article 49(1)", "provider",
          "Register yourself and the system in the EU database before market placement."),
    _rule("post-market", "Article 72(1)", "provider",
          "Set up and document a post-market monitoring system."),
    _rule("incidents", "Article 73(1)", "provider",
          "Report serious incidents to the market surveillance authorities."),
    _rule("corrective-actions", "Article 20(1)", "provider",
          "Correct, withdraw or recall a non-conforming system and inform the supply chain."),
    _rule("authorised-rep", "Article 22(1)", "provider",
          "If established outside the EU, appoint an authorised representative in the EU."),
    # --- deployer ---------------------------------------------------------
    _rule("use-as-instructed", "Article 26(1)", "deployer",
          "Use the system in accordance with the provider's instructions for use."),
    _rule("assign-oversight", "Article 26(2)", "deployer",
          "Assign human oversight to people with the necessary competence, training and authority."),
    _rule("input-data", "Article 26(4)", "deployer",
          "Ensure input data under your control is relevant and sufficiently representative."),
    _rule("monitor", "Article 26(5)", "deployer",
          "Monitor operation and inform the provider and authorities of risks and serious incidents."),
    _rule("keep-logs", "Article 26(6)", "deployer",
          "Keep the automatically generated logs under your control for at least six months."),
    _rule("inform-workers", "Article 26(7)", "deployer",
          "If used at the workplace, inform workers' representatives and affected workers beforehand."),
    _rule("dpia", "Article 26(9)", "deployer",
          "Use the provider's information to carry out a data protection impact assessment where required."),
    _rule("inform-persons", "Article 26(11)", "deployer",
          "Inform people that they are subject to a high-risk AI system that helps make decisions about them."),
    _rule("fria", "Article 27(1)", "deployer",
          "If you are a public body, provide public services, or use it for credit scoring or life/health "
          "insurance pricing: perform a fundamental rights impact assessment before first use."),
    _rule("public-registration", "Article 49(3)", "deployer",
          "If you are a public authority, register your use of the system in the EU database."),
    _rule("explanation", "Article 86(1)", "deployer",
          "Be ready to give affected persons a clear explanation of the system's role in a decision."),
    # --- importer ---------------------------------------------------------
    _rule("importer-verify", "Article 23(1)", "importer",
          "Before market placement, verify the conformity assessment, documentation, CE marking and "
          "authorised representative."),
    _rule("importer-stop", "Article 23(2)", "importer",
          "Do not place a system on the market that you have reason to consider non-conforming."),
    _rule("importer-identify", "Article 23(3)", "importer",
          "Put your name and contact address on the system, its packaging or documentation."),
    _rule("importer-records", "Article 23(5)", "importer",
          "Keep the certificate, instructions and declaration of conformity for 10 years."),
    _rule("importer-cooperate", "Article 23(7)", "importer",
          "Cooperate with national competent authorities."),
    # --- distributor ------------------------------------------------------
    _rule("distributor-verify", "Article 24(1)", "distributor",
          "Before making the system available, verify the CE marking, declaration of conformity "
          "and instructions for use."),
    _rule("distributor-stop", "Article 24(2)", "distributor",
          "Do not make a system available that you have reason to consider non-conforming."),
    _rule("distributor-correct", "Article 24(4)", "distributor",
          "Take or trigger corrective actions for non-conforming systems you made available."),
    _rule("distributor-cooperate", "Article 24(6)", "distributor",
          "Cooperate with national competent authorities."),
    # --- anyone who is not the provider -----------------------------------
    _rule("becomes-provider", "Article 25(1)", "all",
          "Note: putting your own name on the system, substantially modifying it or changing its "
          "intended purpose makes you its provider, with all provider obligations."),
]  # fmt: skip

# Transparency duties, keyed by the Article 50 paragraph that was matched.
TRANSPARENCY: dict[str, ObligationRule] = {
    "Article 50(1)": _rule("disclose-ai", "Article 50(1)", "provider",
        "Design the system so that people are told they are interacting with an AI system."),
    "Article 50(2)": _rule("mark-synthetic", "Article 50(2)", "provider",
        "Mark generated audio, image, video or text as artificially generated in a machine-readable way."),
    "Article 50(3)": _rule("inform-exposed", "Article 50(3)", "deployer",
        "Inform people exposed to emotion recognition or biometric categorisation that it is in operation."),
    "Article 50(4)": _rule("label-deepfake", "Article 50(4)", "deployer",
        "Disclose that deep-fake content, or AI-generated text on matters of public interest, is artificial."),
}  # fmt: skip
TRANSPARENCY_TIMING = _rule(
    "disclosure-timing", "Article 50(5)", "all",
    "Give this information clearly and at the latest at the first interaction or exposure.",
)  # fmt: skip

# Annex III system that the provider considers not high-risk (Article 6(3)).
EXEMPTION: list[ObligationRule] = [
    _rule("document-exemption", "Article 6(4)", "provider",
          "Document your assessment that the system is not high-risk before market placement."),
    _rule("register-exemption", "Article 49(2)", "provider",
          "Register the system in the EU database even though you assessed it as not high-risk."),
]  # fmt: skip

VOLUNTARY = _rule(
    "codes-of-conduct", "Article 95(1)", "all",
    "Optional: follow a voluntary code of conduct applying high-risk requirements.",
)

BY_TIER: dict[Tier, list[ObligationRule]] = {
    "prohibited": PROHIBITED,
    "high_risk": HIGH_RISK + GENERAL,
    "limited_risk": GENERAL + [VOLUNTARY],
    "minimal_risk": GENERAL + [VOLUNTARY],
}


def _attach_translations() -> None:
    """Add the German wording (kept in i18n.py with all other UI text)."""
    from copilot.i18n import OBLIGATIONS_DE

    for rule in all_rules():
        if rule.id in OBLIGATIONS_DE:
            rule.text["de"] = OBLIGATIONS_DE[rule.id]


def all_rules() -> list[ObligationRule]:
    """Every rule in the table (used by the test that checks citations)."""
    return (
        GENERAL + PROHIBITED + HIGH_RISK + list(TRANSPARENCY.values())
        + [TRANSPARENCY_TIMING, VOLUNTARY] + EXEMPTION
    )  # fmt: skip


_attach_translations()
