# EU AI Act compliance report

_Generated on 2026-11-18 by the EU AI Act Compliance Copilot (model: openai/gpt-oss-20b)._

> This is an automated first assessment, not legal advice.

## System description

> Our HR department uses software bought from a vendor that ranks incoming CVs and automatically rejects the lowest-scoring applicants.

## Result

| Risk tier | **High-risk** |
|---|---|
| Confidence | 0.90 |
| Your role | Deployer |
| Legal basis | Annex III(4), Article 6(2), Article 6(3) |

## Reasoning

### 1. Prohibited practices (Article 5)

**Answer:** no (high)

The system ranks CVs and automatically rejects applicants, which is a single decision-making use, not a prohibited practice such as subliminal manipulation, exploitation of vulnerabilities, social scoring over time, criminal risk assessment, facial recognition database expansion, emotion inference in workplace/education, or biometric categorisation of protected characteristics.

### 2. High-risk classification (Article 6, Annex III)

**Answer:** yes (high)

The system is used for recruitment or selection of natural persons, matching Annex III(4)(a) under Article 6(2). The exemption in Article 6(3) does not apply because the system profiles natural persons and materially influences decision outcomes.

**Evidence:**

- **Article 6(2)** (verified): "AI systems referred to in Annex III shall be considered to be high-risk."
- **Annex III(4)** (verified): "AI systems intended to be used for the recruitment or selection of natural persons, in particular to place targeted job advertisements, to analyse and filter job applications, and to evaluate candidates."
- **Article 6(3)** (verified): "Notwithstanding the first subparagraph, an AI system referred to in Annex III shall always be considered to be high-risk where the AI system performs profiling of natural persons."

### 3. Transparency obligations (Article 50)

**Answer:** no (high)

The system does not interact directly with natural persons, nor does it generate synthetic media, perform emotion recognition, biometric categorisation, or produce deep fakes or public‑interest text. Therefore none of the Article 50 paragraphs apply.

### 4. Your role (Article 3)

**Answer:** Deployer (high)

The organisation uses the system under its own authority in a professional activity.

**Evidence:**

- **Article 3(4)** (verified): "‘deployer’ means a natural or legal person, public authority, agency or other body using an AI system under its authority"

## Obligations that apply to you

- [ ] Use the system in accordance with the provider's instructions for use. (Article 26(1))
- [ ] Assign human oversight to people with the necessary competence, training and authority. (Article 26(2))
- [ ] Ensure input data under your control is relevant and sufficiently representative. (Article 26(4))
- [ ] Monitor operation and inform the provider and authorities of risks and serious incidents. (Article 26(5))
- [ ] Keep the automatically generated logs under your control for at least six months. (Article 26(6))
- [ ] If used at the workplace, inform workers' representatives and affected workers beforehand. (Article 26(7))
- [ ] Use the provider's information to carry out a data protection impact assessment where required. (Article 26(9))
- [ ] Inform people that they are subject to a high-risk AI system that helps make decisions about them. (Article 26(11))
- [ ] If you are a public body, provide public services, or use it for credit scoring or life/health insurance pricing: perform a fundamental rights impact assessment before first use. (Article 27(1))
- [ ] If you are a public authority, register your use of the system in the EU database. (Article 49(3))
- [ ] Be ready to give affected persons a clear explanation of the system's role in a decision. (Article 86(1))
- [ ] Note: putting your own name on the system, substantially modifying it or changing its intended purpose makes you its provider, with all provider obligations. (Article 25(1))
- [ ] Ensure staff who operate or use the system have a sufficient level of AI literacy. (Article 4)

## Obligations for other roles

- Establish, document and maintain a risk management system over the whole lifecycle. (Article 9(1), Provider)
- Use training, validation and test data that meet the data-governance quality criteria. (Article 10(1), Provider)
- Draw up the technical documentation (Annex IV) before market placement and keep it current. (Article 11(1), Provider)
- Build in automatic recording of events (logs) over the system's lifetime. (Article 12(1), Provider)
- Make the system transparent enough for deployers and supply instructions for use. (Article 13(1), Provider)
- Design the system so that people can effectively oversee it while it is in use. (Article 14(1), Provider)
- Achieve and declare appropriate levels of accuracy, robustness and cybersecurity. (Article 15(1), Provider)
- Run a quality management system, pass the conformity assessment, draw up the EU declaration of conformity and affix the CE marking before market placement. (Article 16, Provider)
- Register yourself and the system in the EU database before market placement. (Article 49(1), Provider)
- Set up and document a post-market monitoring system. (Article 72(1), Provider)
- Report serious incidents to the market surveillance authorities. (Article 73(1), Provider)
- Correct, withdraw or recall a non-conforming system and inform the supply chain. (Article 20(1), Provider)
- If established outside the EU, appoint an authorised representative in the EU. (Article 22(1), Provider)
- Before market placement, verify the conformity assessment, documentation, CE marking and authorised representative. (Article 23(1), Importer)
- Do not place a system on the market that you have reason to consider non-conforming. (Article 23(2), Importer)
- Put your name and contact address on the system, its packaging or documentation. (Article 23(3), Importer)
- Keep the certificate, instructions and declaration of conformity for 10 years. (Article 23(5), Importer)
- Cooperate with national competent authorities. (Article 23(7), Importer)
- Before making the system available, verify the CE marking, declaration of conformity and instructions for use. (Article 24(1), Distributor)
- Do not make a system available that you have reason to consider non-conforming. (Article 24(2), Distributor)
- Take or trigger corrective actions for non-conforming systems you made available. (Article 24(4), Distributor)
- Cooperate with national competent authorities. (Article 24(6), Distributor)

## Warnings

- This is an automated first assessment, not legal advice.

## Source passages

_Quoted legal text is from the English version of the Act._

### Article 6(2) | Classification rules for high-risk AI systems | Chapter III: HIGH-RISK AI SYSTEMS | Section 1: Classification of AI systems as high-risk

p. 191–191

> 2. In addition to the high-risk AI systems referred to in paragraph 1, AI systems referred to in Annex III shall be considered to be high-risk.

### Annex III(4) | High-risk AI systems referred to in Article 6(2)

p. 426–426

> High-risk AI systems pursuant to Article 6(2) are the AI systems listed in any of the following areas:
> 4. Employment, workers management and access to self-employment:
> (a) AI systems intended to be used for the recruitment or selection of natural persons, in particular to place targeted job advertisements, to analyse and filter job applications, and to evaluate candidates;
> (b) AI systems intended to be used to make decisions affecting terms of work-related relationships, the promotion or termination of work-related contractual relationships, to allocate tasks based on individual behaviour or personal traits or characteristics or to monitor and evaluate the performance and behaviour of persons in such relationships.

### Article 6(3) | Classification rules for high-risk AI systems | Chapter III: HIGH-RISK AI SYSTEMS | Section 1: Classification of AI systems as high-risk

p. 191–191

> 3. By derogation from paragraph 2, an AI system shall not be considered to be high-risk if it does not pose a significant risk of harm to the health, safety or fundamental rights of natural persons, including by not materially influencing the outcome of decision making. This shall be the case where one or more of the following conditions are fulfilled:
> (a) the AI system is intended to perform a narrow procedural task;
> (b) the AI system is intended to improve the result of a previously completed human activity;
> (c) the AI system is intended to detect decision-making patterns or deviations from prior decision-making patterns and is not meant to replace or influence the previously completed human assessment, without proper human review; or
> (d) the AI system is intended to perform a preparatory task to an assessment relevant for the purposes of the use cases listed in Annex III. Notwithstanding the first subparagraph, an AI system referred to in Annex III shall always be considered to be high-risk where the AI system performs profiling of natural persons.

### Article 3(4) | Definitions | Chapter I: GENERAL PROVISIONS

p. 167–167

> (4) ‘deployer’ means a natural or legal person, public authority, agency or other body using an AI system under its authority except where the AI system is used in the course of a personal non-professional activity;

## Method

Each legal question was checked in its own step against the provisions that decide it, loaded by citation, plus passages found by hybrid search. Every citation was then verified against the text of the Act; citations that could not be found were removed, and a finding without a verified citation was downgraded to 'unclear'. The obligations are taken from a fixed table that links each duty to its article.
