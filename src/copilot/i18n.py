"""All user-facing text in one place, in English and German.

``t("key", "de", name=value)`` returns the German string with the
placeholders filled in. A missing German entry falls back to English, and
a missing key returns the key itself, so a forgotten translation shows up
visibly instead of crashing.

Stage 2 holds the agent's messages; the app's interface text is added to
the same table in Stage 6.
"""

from __future__ import annotations

TRANSLATIONS: dict[str, dict[str, str]] = {
    # --- names -------------------------------------------------------------
    "lang.name": {"en": "English", "de": "German"},
    "tier.prohibited": {"en": "Prohibited", "de": "Verboten"},
    "tier.high_risk": {"en": "High-risk", "de": "Hochrisiko"},
    "tier.limited_risk": {"en": "Limited risk", "de": "Begrenztes Risiko"},
    "tier.minimal_risk": {"en": "Minimal risk", "de": "Minimales Risiko"},
    "role.provider": {"en": "Provider", "de": "Anbieter"},
    "role.deployer": {"en": "Deployer", "de": "Betreiber"},
    "role.importer": {"en": "Importer", "de": "Einführer"},
    "role.distributor": {"en": "Distributor", "de": "Händler"},
    "step.prohibited": {
        "en": "Prohibited practices (Article 5)",
        "de": "Verbotene Praktiken (Artikel 5)",
    },
    "step.high_risk": {
        "en": "High-risk classification (Article 6, Annex III)",
        "de": "Hochrisiko-Einstufung (Artikel 6, Anhang III)",
    },
    "step.transparency": {
        "en": "Transparency obligations (Article 50)",
        "de": "Transparenzpflichten (Artikel 50)",
    },
    "step.role": {"en": "Your role (Article 3)", "de": "Ihre Rolle (Artikel 3)"},
    # --- follow-up questions for missing key facts -----------------------
    "question.purpose": {
        "en": "What is the system used for, and what does its output decide or influence?",
        "de": "Wofür wird das System eingesetzt, und was entscheidet oder beeinflusst seine Ausgabe?",
    },
    "question.affected_persons": {
        "en": "Whose data does the system process, and who is affected by its results?",
        "de": "Wessen Daten verarbeitet das System, und wer ist von den Ergebnissen betroffen?",
    },
    "question.actor": {
        "en": "What is your organisation's part: do you develop the system, use it, import it or resell it?",
        "de": "Welche Rolle hat Ihre Organisation: Entwickeln Sie das System, nutzen, importieren oder vertreiben Sie es?",
    },
    # --- warnings ------------------------------------------------------------
    "warn.assumed": {
        "en": "Not stated and therefore assumed unknown: {fields}. The result may change once this is clarified.",
        "de": "Nicht angegeben und daher als unbekannt behandelt: {fields}. Das Ergebnis kann sich nach Klärung ändern.",
    },
    "warn.ungrounded": {
        "en": "{step}: the model answered 'yes' but no citation could be verified in the Act, so the finding was downgraded to 'unclear'.",
        "de": "{step}: Das Modell antwortete mit 'ja', aber kein Zitat ließ sich im Gesetzestext bestätigen. Der Befund wurde auf 'unklar' herabgestuft.",
    },
    "warn.unclear": {
        "en": "{step}: could not be decided from the description. Have a person review this point.",
        "de": "{step}: Anhand der Beschreibung nicht entscheidbar. Bitte von einer Fachperson prüfen lassen.",
    },
    "warn.removed": {
        "en": "{step}: {n} citation(s) were removed because they could not be found in the retrieved text.",
        "de": "{step}: {n} Zitat(e) wurden entfernt, weil sie im abgerufenen Text nicht auffindbar waren.",
    },
    "warn.flagged": {
        "en": "{step}: {n} quote(s) could not be matched word-for-word and are flagged.",
        "de": "{step}: {n} Zitat(e) ließen sich nicht wörtlich bestätigen und sind markiert.",
    },
    "warn.role_unknown": {
        "en": "Your role could not be determined, so obligations for providers and deployers are both listed.",
        "de": "Ihre Rolle ließ sich nicht bestimmen. Daher sind die Pflichten für Anbieter und Betreiber aufgeführt.",
    },
    "warn.not_legal_advice": {
        "en": "This is an automated first assessment, not legal advice.",
        "de": "Dies ist eine automatisierte Ersteinschätzung und keine Rechtsberatung.",
    },
    # --- documents (model card, compliance report) --------------------------
    "doc.todo": {"en": "[to be completed]", "de": "[noch zu ergänzen]"},
    "doc.not_stated": {"en": "not stated", "de": "nicht angegeben"},
    "doc.generated": {
        "en": "Generated on {date} by the EU AI Act Compliance Copilot (model: {model}).",
        "de": "Erstellt am {date} vom EU AI Act Compliance Copilot (Modell: {model}).",
    },
    "doc.draft_note": {
        "en": "Draft generated from a plain-language description. Fields marked {todo} must be completed by the team responsible for the system.",
        "de": "Entwurf auf Basis einer Freitextbeschreibung. Mit {todo} markierte Felder muss das verantwortliche Team ergänzen.",
    },
    "doc.english_quotes": {
        "en": "Quoted legal text is from the English version of the Act.",
        "de": "Zitierte Rechtstexte stammen aus der englischen Fassung der Verordnung.",
    },
    "card.title": {"en": "Model card (draft)", "de": "Model Card (Entwurf)"},
    "card.details": {"en": "System details", "de": "Angaben zum System"},
    "card.summary": {"en": "Summary", "de": "Zusammenfassung"},
    "card.purpose": {"en": "Intended purpose", "de": "Zweckbestimmung"},
    "card.sector": {"en": "Sector", "de": "Sektor"},
    "card.users": {"en": "Operated by", "de": "Betrieben von"},
    "card.affected": {"en": "Affected persons", "de": "Betroffene Personen"},
    "card.data": {"en": "Data processed", "de": "Verarbeitete Daten"},
    "card.oversight": {"en": "Human oversight", "de": "Menschliche Aufsicht"},
    "card.classification": {"en": "EU AI Act classification", "de": "Einstufung nach der KI-Verordnung"},
    "card.tier": {"en": "Risk tier", "de": "Risikostufe"},
    "card.confidence": {"en": "Confidence", "de": "Konfidenz"},
    "card.role": {"en": "Your role", "de": "Ihre Rolle"},
    "card.basis": {"en": "Legal basis", "de": "Rechtsgrundlage"},
    "card.version": {"en": "Name and version", "de": "Name und Version"},
    "card.out_of_scope": {"en": "Out-of-scope uses", "de": "Nicht vorgesehene Verwendungen"},
    "card.performance": {"en": "Performance, accuracy and robustness", "de": "Leistung, Genauigkeit und Robustheit"},
    "card.limitations": {"en": "Known limitations and risks", "de": "Bekannte Grenzen und Risiken"},
    "card.transparency": {"en": "Transparency measures", "de": "Transparenzmaßnahmen"},
    "card.contact": {"en": "Contact", "de": "Kontakt"},
    "report.title": {"en": "EU AI Act compliance report", "de": "Bericht zur Einhaltung der KI-Verordnung"},
    "report.description": {"en": "System description", "de": "Systembeschreibung"},
    "report.result": {"en": "Result", "de": "Ergebnis"},
    "report.trace": {"en": "Reasoning", "de": "Begründung"},
    "report.answer": {"en": "Answer", "de": "Antwort"},
    "report.evidence": {"en": "Evidence", "de": "Belege"},
    "report.removed": {"en": "Removed (not grounded in the text)", "de": "Entfernt (nicht im Text belegt)"},
    "report.obligations": {"en": "Obligations that apply to you", "de": "Pflichten, die für Sie gelten"},
    "report.other_obligations": {"en": "Obligations for other roles", "de": "Pflichten für andere Rollen"},
    "report.warnings": {"en": "Warnings", "de": "Hinweise"},
    "report.sources": {"en": "Source passages", "de": "Quelltexte"},
    "report.method": {"en": "Method", "de": "Methode"},
    "report.method_text": {
        "en": "Each legal question was checked in its own step against the provisions that decide it, loaded by citation, plus passages found by hybrid search. Every citation was then verified against the text of the Act; citations that could not be found were removed, and a finding without a verified citation was downgraded to 'unclear'. The obligations are taken from a fixed table that links each duty to its article.",
        "de": "Jede Rechtsfrage wurde in einem eigenen Schritt anhand der entscheidenden Vorschriften geprüft, die per Zitat geladen und durch Treffer einer hybriden Suche ergänzt wurden. Anschließend wurde jedes Zitat mit dem Gesetzestext abgeglichen: Nicht auffindbare Zitate wurden entfernt, und ein Befund ohne bestätigtes Zitat wurde auf 'unklar' herabgestuft. Die Pflichten stammen aus einer festen Tabelle, die jede Pflicht mit ihrem Artikel verknüpft.",
    },
    "answer.yes": {"en": "yes", "de": "ja"},
    "answer.no": {"en": "no", "de": "nein"},
    "answer.unclear": {"en": "unclear", "de": "unklar"},
    "status.verified": {"en": "verified", "de": "bestätigt"},
    "status.quote_mismatch": {"en": "quote not matched", "de": "Zitat nicht bestätigt"},
    "status.not_in_context": {"en": "not in retrieved text", "de": "nicht im abgerufenen Text"},
    "status.unknown_citation": {"en": "no such provision", "de": "Vorschrift existiert nicht"},
    # --- Streamlit interface (German added in Stage 6) ---------------------
    "ui.title": {
        "en": "EU AI Act Compliance Copilot",
        "de": "EU AI Act Compliance Copilot",
    },
    "ui.subtitle": {
        "en": "Describe an AI system in plain language. The copilot classifies its risk tier under the EU AI Act, shows every step of its reasoning with verified citations, and lists the obligations that apply to you.",
        "de": "Beschreiben Sie ein KI-System in eigenen Worten. Der Copilot ordnet es einer Risikostufe der KI-Verordnung zu, zeigt jeden Schritt seiner Begründung mit geprüften Zitaten und listet die Pflichten auf, die für Sie gelten.",
    },
    "ui.input_label": {
        "en": "Describe your AI system",
        "de": "Beschreiben Sie Ihr KI-System",
    },
    "ui.input_help": {
        "en": "What does it do, who uses it, whose data does it process, and does your organisation build, use, import or resell it?",
        "de": "Was macht es, wer nutzt es, wessen Daten verarbeitet es, und entwickelt, nutzt, importiert oder vertreibt Ihre Organisation es?",
    },
    "ui.analyse": {
        "en": "Analyse",
        "de": "Analysieren",
    },
    "ui.running": {
        "en": "Analysing… this takes about a minute on the free model tier.",
        "de": "Analyse läuft … das dauert mit dem kostenlosen Modellzugang etwa eine Minute.",
    },
    "ui.examples": {
        "en": "Examples",
        "de": "Beispiele",
    },
    "ui.how_title": {
        "en": "How it works",
        "de": "So funktioniert es",
    },
    "ui.how": {
        "en": "1. Extracts the key facts and asks if something important is missing.\n2. Checks prohibited practices, high-risk rules and transparency duties, each in its own step against the provisions that decide it.\n3. Determines your role.\n4. Verifies every citation against the text of the Act and removes what it cannot ground.",
        "de": "1. Erfasst die wichtigsten Fakten und fragt nach, wenn etwas Wesentliches fehlt.\n2. Prüft verbotene Praktiken, Hochrisiko-Regeln und Transparenzpflichten, jeweils in einem eigenen Schritt anhand der entscheidenden Vorschriften.\n3. Bestimmt Ihre Rolle.\n4. Gleicht jedes Zitat mit dem Gesetzestext ab und entfernt, was sich nicht belegen lässt.",
    },
    "ui.model": {
        "en": "Model: {model}",
        "de": "Modell: {model}",
    },
    "ui.questions_intro": {
        "en": "A few key facts are missing. Answering them makes the result more reliable.",
        "de": "Einige wichtige Angaben fehlen. Ihre Antworten machen das Ergebnis zuverlässiger.",
    },
    "ui.continue": {
        "en": "Continue",
        "de": "Weiter",
    },
    "ui.skip": {
        "en": "Skip and analyse anyway",
        "de": "Überspringen und trotzdem analysieren",
    },
    "ui.tier": {
        "en": "Risk tier",
        "de": "Risikostufe",
    },
    "ui.confidence": {
        "en": "Confidence",
        "de": "Konfidenz",
    },
    "ui.role": {
        "en": "Your role",
        "de": "Ihre Rolle",
    },
    "ui.unknown": {
        "en": "Unknown",
        "de": "Unbekannt",
    },
    "ui.tab_trace": {
        "en": "Reasoning trace",
        "de": "Begründung",
    },
    "ui.tab_checklist": {
        "en": "Checklist",
        "de": "Checkliste",
    },
    "ui.tab_sources": {
        "en": "Sources",
        "de": "Quellen",
    },
    "ui.tab_facts": {
        "en": "Extracted facts",
        "de": "Erfasste Fakten",
    },
    "ui.removed": {
        "en": "Removed as ungrounded",
        "de": "Als unbelegt entfernt",
    },
    "ui.retrieved": {
        "en": "Provisions reviewed in this step",
        "de": "In diesem Schritt geprüfte Vorschriften",
    },
    "ui.page": {
        "en": "Page {start}–{end} of the source PDF",
        "de": "Seite {start}–{end} des Quell-PDFs",
    },
    "ui.progress": {
        "en": "{done} of {total} done",
        "de": "{done} von {total} erledigt",
    },
    "ui.other_roles": {
        "en": "Obligations for other roles ({n})",
        "de": "Pflichten für andere Rollen ({n})",
    },
    "ui.no_sources": {
        "en": "No citations were kept.",
        "de": "Es wurden keine Zitate übernommen.",
    },
    "ui.missing": {
        "en": "Not stated in the description",
        "de": "In der Beschreibung nicht angegeben",
    },
    "ui.download_card": {
        "en": "Download model card",
        "de": "Model Card herunterladen",
    },
    "ui.download_report": {
        "en": "Download compliance report",
        "de": "Bericht herunterladen",
    },
    "ui.new": {
        "en": "New analysis",
        "de": "Neue Analyse",
    },
    "ui.error": {
        "en": "The analysis failed: {error}",
        "de": "Die Analyse ist fehlgeschlagen: {error}",
    },
    "ui.too_short": {
        "en": "Please describe the system in at least a sentence.",
        "de": "Bitte beschreiben Sie das System in mindestens einem Satz.",
    },
    "ui.language": {"en": "Language", "de": "Sprache"},
    "verdict.role": {"en": "You are the {role} of this system.", "de": "Sie sind {role} dieses Systems."},
    "verdict.role_unknown": {
        "en": "Your role could not be determined from the description.",
        "de": "Ihre Rolle ließ sich aus der Beschreibung nicht bestimmen.",
    },
    "verdict.pyramid": {
        "en": "Risk pyramid of the AI Act. This system: {tier}.",
        "de": "Risikopyramide der KI-Verordnung. Dieses System: {tier}.",
    },
    "verdict.confidence": {"en": "Confidence {value}", "de": "Konfidenz {value}"},
    "verdict.step_conf": {"en": "({level} confidence)", "de": "(Konfidenz: {level})"},
    "ui.quota": {
        "en": "The free language-model quota of this demo is used up for the moment. Please try again later, or run the copilot locally with your own free API key (see the README).",
        "de": "Das kostenlose Kontingent des Sprachmodells für diese Demo ist im Moment aufgebraucht. Bitte versuchen Sie es später erneut oder starten Sie den Copilot lokal mit einem eigenen kostenlosen API-Schlüssel (siehe README).",
    },
    "ui.other_language": {
        "en": "This result was generated in German. Run the analysis again to get it in English.",
        "de": "Dieses Ergebnis wurde auf Englisch erstellt. Starten Sie die Analyse erneut, um es auf Deutsch zu erhalten.",
    },
    "ui.rerun": {"en": "Analyse again in English", "de": "Erneut auf Deutsch analysieren"},
    "conf.high": {"en": "high", "de": "hoch"},
    "conf.medium": {"en": "medium", "de": "mittel"},
    "conf.low": {"en": "low", "de": "niedrig"},
    "ui.citation_note": {
        "en": "",
        "de": "Zitierte Rechtstexte stammen aus der englischen Fassung der Verordnung.",
    },
}


# German wording of the obligations checklist. The English wording lives
# next to each rule in agent/provisions.py; ids must match (a test checks).
OBLIGATIONS_DE: dict[str, str] = {
    "ai-literacy": "Sicherstellen, dass das Personal, das das System betreibt oder nutzt, über ausreichende KI-Kompetenz verfügt.",
    "stop": "Das System in der beschriebenen Form nicht in der EU in Verkehr bringen, in Betrieb nehmen oder verwenden.",
    "fines": "Beachten: Verstöße gegen ein Verbot ziehen die höchsten Geldbußen der Verordnung nach sich (bis zu 35 Mio. EUR oder 7 % des weltweiten Jahresumsatzes).",
    "risk-management": "Ein Risikomanagementsystem über den gesamten Lebenszyklus einrichten, dokumentieren und aufrechterhalten.",
    "data-governance": "Trainings-, Validierungs- und Testdaten verwenden, die die Qualitätskriterien der Daten-Governance erfüllen.",
    "technical-documentation": "Die technische Dokumentation (Anhang IV) vor dem Inverkehrbringen erstellen und aktuell halten.",
    "logging": "Eine automatische Aufzeichnung von Ereignissen (Protokolle) über die Lebensdauer des Systems einbauen.",
    "instructions": "Das System für Betreiber hinreichend transparent gestalten und eine Betriebsanleitung bereitstellen.",
    "human-oversight": "Das System so gestalten, dass Menschen es während der Nutzung wirksam beaufsichtigen können.",
    "accuracy": "Ein angemessenes Maß an Genauigkeit, Robustheit und Cybersicherheit erreichen und angeben.",
    "provider-duties": "Ein Qualitätsmanagementsystem betreiben, die Konformitätsbewertung durchlaufen, die EU-Konformitätserklärung ausstellen und vor dem Inverkehrbringen die CE-Kennzeichnung anbringen.",
    "registration": "Sich selbst und das System vor dem Inverkehrbringen in der EU-Datenbank registrieren.",
    "post-market": "Ein System zur Beobachtung nach dem Inverkehrbringen einrichten und dokumentieren.",
    "incidents": "Schwerwiegende Vorfälle den Marktüberwachungsbehörden melden.",
    "corrective-actions": "Ein nicht konformes System korrigieren, zurücknehmen oder zurückrufen und die Lieferkette informieren.",
    "authorised-rep": "Bei Sitz außerhalb der EU einen Bevollmächtigten in der EU benennen.",
    "use-as-instructed": "Das System gemäß der Betriebsanleitung des Anbieters verwenden.",
    "assign-oversight": "Die menschliche Aufsicht Personen mit der nötigen Kompetenz, Schulung und Befugnis übertragen.",
    "input-data": "Sicherstellen, dass Eingabedaten unter Ihrer Kontrolle relevant und hinreichend repräsentativ sind.",
    "monitor": "Den Betrieb überwachen und den Anbieter sowie die Behörden über Risiken und schwerwiegende Vorfälle informieren.",
    "keep-logs": "Die automatisch erzeugten Protokolle unter Ihrer Kontrolle mindestens sechs Monate aufbewahren.",
    "inform-workers": "Bei Einsatz am Arbeitsplatz vorab die Arbeitnehmervertretung und die betroffenen Beschäftigten informieren.",
    "dpia": "Mit den Informationen des Anbieters bei Bedarf eine Datenschutz-Folgenabschätzung durchführen.",
    "inform-persons": "Betroffene Personen darüber informieren, dass ein Hochrisiko-KI-System an Entscheidungen über sie mitwirkt.",
    "fria": "Als öffentliche Stelle, Anbieter öffentlicher Dienstleistungen oder bei Kreditwürdigkeitsprüfung bzw. Preisbildung für Lebens- und Krankenversicherungen: vor der ersten Nutzung eine Grundrechte-Folgenabschätzung durchführen.",
    "public-registration": "Als Behörde die Nutzung des Systems in der EU-Datenbank registrieren.",
    "explanation": "Bereit sein, betroffenen Personen die Rolle des Systems bei einer Entscheidung klar zu erläutern.",
    "importer-verify": "Vor dem Inverkehrbringen Konformitätsbewertung, Dokumentation, CE-Kennzeichnung und Bevollmächtigten prüfen.",
    "importer-stop": "Kein System in Verkehr bringen, bei dem Grund zur Annahme besteht, dass es nicht konform ist.",
    "importer-identify": "Namen und Kontaktanschrift auf dem System, seiner Verpackung oder den Unterlagen angeben.",
    "importer-records": "Bescheinigung, Betriebsanleitung und Konformitätserklärung 10 Jahre lang aufbewahren.",
    "importer-cooperate": "Mit den zuständigen nationalen Behörden zusammenarbeiten.",
    "distributor-verify": "Vor der Bereitstellung CE-Kennzeichnung, Konformitätserklärung und Betriebsanleitung prüfen.",
    "distributor-stop": "Kein System bereitstellen, bei dem Grund zur Annahme besteht, dass es nicht konform ist.",
    "distributor-correct": "Für bereitgestellte nicht konforme Systeme Korrekturmaßnahmen ergreifen oder veranlassen.",
    "distributor-cooperate": "Mit den zuständigen nationalen Behörden zusammenarbeiten.",
    "becomes-provider": "Hinweis: Wer das System unter eigenem Namen anbietet, es wesentlich verändert oder seine Zweckbestimmung ändert, wird zum Anbieter mit allen Anbieterpflichten.",
    "disclose-ai": "Das System so gestalten, dass Personen erfahren, dass sie mit einem KI-System interagieren.",
    "mark-synthetic": "Erzeugte Audio-, Bild-, Video- oder Textinhalte maschinenlesbar als künstlich erzeugt kennzeichnen.",
    "inform-exposed": "Personen, die einer Emotionserkennung oder biometrischen Kategorisierung ausgesetzt sind, über deren Betrieb informieren.",
    "label-deepfake": "Offenlegen, dass Deepfakes oder KI-generierte Texte zu Themen von öffentlichem Interesse künstlich erzeugt wurden.",
    "disclosure-timing": "Diese Informationen klar und spätestens bei der ersten Interaktion oder Exposition bereitstellen.",
    "document-exemption": "Ihre Bewertung, dass das System kein Hochrisiko-System ist, vor dem Inverkehrbringen dokumentieren.",
    "register-exemption": "Das System in der EU-Datenbank registrieren, obwohl Sie es als nicht hochriskant bewertet haben.",
    "codes-of-conduct": "Optional: einem freiwilligen Verhaltenskodex folgen, der Hochrisiko-Anforderungen anwendet.",
}


def t(key: str, lang: str = "en", **params: object) -> str:
    """Look up ``key`` in ``lang`` and fill in ``{placeholders}``."""
    entry = TRANSLATIONS.get(key)
    if entry is None:
        return key
    return entry.get(lang, entry["en"]).format(**params)
