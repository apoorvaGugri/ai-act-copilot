# Design decisions

A short guide to *why* the copilot is built the way it is, for code review and interviews. Each
section gives the decision, the alternative I rejected, and the trade-off.

---

## 1. The problem in one sentence

Given a free-text description of an AI system, return the EU AI Act risk tier and the user's
obligations, **with every legal claim traceable to a real provision**. The last part drives most
decisions: a confident answer with a wrong article number is worse than "unclear".

## 2. Chunking along the legal structure

**Decision.** Parse the Act into its legal units: one chunk per recital, per article paragraph and
per annex item. Long units are split by lettered point, and the point keeps the paragraph's
introductory sentence as `context`. Only as a last resort are they cut into sentence windows.
Each chunk carries its citation ("Article 5(1)(f)"), title, chapter, section, pages and
cross-references.

**Rejected.** Fixed-size chunks (e.g. 512 tokens with overlap). Simple, but a chunk would then
straddle two provisions and could not be cited.

**Why it matters.** Every retrieved passage *is* a citable provision, so verification can look a
citation up exactly. The parser checks itself against the known shape of the Act (180 recitals,
113 articles, 13 annexes) and falls back to a bundled text file if PDF extraction goes wrong.

**Details worth knowing.** Numbered markers are accepted only if they continue the sequence
(paragraph 3 must follow 2), which stops wrapped lines like "13. " being read as paragraphs.
Roman sub-points are told apart from letters: "(i)" is roman if "(ii)" follows.

## 3. Hybrid retrieval, measured instead of assumed

**Decision.** BM25 and multilingual dense embeddings, fused with Reciprocal Rank Fusion, then a
cross-encoder reranker.

- **BM25** catches exact legal tokens ("Annex III", "deployer"). **Embeddings** catch paraphrases
  and German queries.
- **RRF** combines ranks, not scores, so BM25 scores and cosine similarities never need to be
  calibrated against each other.
- **Cross-encoder** reads query and passage together: more accurate, too slow for the whole
  corpus, so it only re-orders the top 20.

**Measured, not assumed.** On 18 labelled queries, reranking raised Hit@5 from 0.44 to 0.67. My
first guess was wrong: I had made the reranker a "third vote" in the fusion because its raw scores
looked poor, but the measurement showed letting it decide the order was clearly better. The
lesson: build the evaluation before tuning.

**Rejected.** A vector database. With about 950 passages, a NumPy matrix product takes under a
millisecond; a database would add a service and no speed.

## 4. Don't make search find what you already know

**Decision.** Each legal check loads its decisive provisions **by citation**: all of
Article 5(1)(a)–(h), Article 6 with all of Annex III, and Article 50(1)–(4). Search only adds
supporting context.

**Why.** These lists are short and closed. The retrieval evaluation showed that plain-language
descriptions ("chatbot", "credit scoring for loans") often share no words with the legal text,
and German queries fared worse. Retrieval failure is the most common RAG failure, and here it can
be designed out.

**Trade-off.** Higher token cost per check (Annex III alone is about 1,500 tokens). Annex I
(product-safety legislation) is not loaded for that reason: on the free tier's 8,000 tokens per
minute it would not fit.

## 5. An agent with fixed steps, not a free-roaming one

**Decision.** A LangGraph state machine with fixed nodes:
**extract → (follow-up questions) → prohibited → high-risk → transparency → role → finalize.**
A "prohibited" result skips straight to the role step.

**Rejected.** A ReAct-style agent that picks its own tools. The legal test has a known order, so
letting the model plan it adds failure modes (skipped checks, loops) and makes runs harder to
compare.

**Why separate steps.** Each prompt asks one legal question with only the provisions for that
question. The trace shows exactly which step decided the tier, and each step can be evaluated and
fixed on its own.

**Engineering notes.** The graph is declared once as data and compiled with LangGraph; a 15-line
fallback runner executes the same declaration, and a test checks that both give identical
results. One LangGraph gotcha caught in testing: node names must not equal state keys, so the
`role` node became `determine_role`.

## 6. Verification in code, not by another LLM

**Decision.** The model must back every answer with (citation, verbatim quote) pairs. Plain
Python then checks each pair:

| Outcome | Meaning | Action |
|---|---|---|
| `verified` | citation was shown to the model and the quote is in it | kept |
| `quote_mismatch` | citation is real, quote not found | kept, flagged |
| `not_in_context` | real provision, but not shown in this step | removed |
| `unknown_citation` | no such provision | removed |

A "yes" survives only if at least one **verified** citation comes from a provision that can
legally carry it (e.g. a point of Article 5(1)); otherwise it becomes "unclear".

**Rejected.** An LLM-as-judge verifier. It costs another call and can hallucinate too; string
matching is free, deterministic and testable.

**Known limit, found by the evaluation.** Verification proves a quote *exists*, not that the law
was *applied* correctly. The agent once called a hiring chatbot "social scoring" by quoting real
fragments of Article 5(1)(c) joined with "...", leaving out its conditions. The fix was in the
prompt: it now states what social scoring requires and forbids dropping conditions with "...".
Because I changed the prompt after seeing a test case, the README says so and the evaluation
re-runs the agent automatically (runs are versioned).

## 7. The model never decides the tier, the score or the duties

**Decision.** The LLM answers yes/no/unclear per check. Plain rules turn that into the result:

- **Tier** = the strictest check with a grounded "yes".
- **Confidence** = the model's confidence in the deciding check, discounted for each "unclear"
  check, unverifiable quotes, and missing facts.
- **Obligations** come from a reviewed table (Articles 4, 9–27, 49, 50, 72, 73, 86, 95), each tied
  to its article and its addressee (provider, deployer, importer, distributor). A unit test
  checks that every cited article exists in the parsed Act.

**Why.** The checklist is the part people act on, so it must not contain an invented duty.
Deterministic assembly also makes the output explainable and the same every time.

## 8. Structured output that cannot silently break

Every model reply is parsed into a Pydantic model. On invalid JSON the model gets **one repair
attempt** with the validation error; after that the call fails loudly. The LLM client speaks the
OpenAI-compatible API using only the standard library, so the provider is a config value (Groq
today; Ollama, vLLM or OpenRouter tomorrow). It waits out per-minute rate limits, and on the daily
limit it stops at once with its own error type, which lets batch jobs save progress and exit.

## 9. Evaluation designed to be fair and honest

- **Three systems, one variable:** LLM alone, simple RAG (top 8 passages, one call), full agent.
  Same model, temperature 0 and output format.
- **Metrics:** tier accuracy (with hard-case and German breakdowns), role accuracy, citation
  correctness (does it cite the provision that decides the case?), hallucination rate (share of
  displayed citations not grounded in the Act). One scoring function for every system, so the
  agent gets no credit for having checked itself.
- **The labels are mine.** 30 cases is enough to show *where* a design helps (e.g. the LLM alone
  missed prohibited practices and repeatedly cited Annex III point (2) for unrelated high-risk areas), not a
  benchmark.
- **Practicalities:** the runner saves each (system, case) result as it arrives, resumes after
  the daily quota, and re-runs results produced by an older version of a system.

## 10. Serving and deployment

- **FastAPI** exposes `/classify`, `/provisions` (source text for clickable citations) and
  `/documents`. The agent and models load once at startup.
- **Streamlit** talks to a `Backend` interface: HTTP when `COPILOT_API_URL` is set, otherwise
  in-process. The same UI code runs in the two-process setup and as a single container on
  Hugging Face.
- **Docker** bakes the index and both models into the image, so a container starts in seconds.
  It uses CPU-only PyTorch, which saves about 2 GB.
- **Light mode for free hosting.** The ML stack is an optional extra. Without it the copilot uses
  BM25 only and needs ~300 MB instead of ~1.5 GB, which fits Streamlit Community Cloud's free tier.
  The legal checks don't change, because they load their provisions by citation. Hugging Face
  moved Docker Spaces to a paid plan in 2026, which is why the demo isn't hosted there.
- **CI** runs the tests on every push without an API key or downloads: the tests use the real
  Act text with fake models and a scripted LLM.

## 11. Two languages, one source of truth

All interface text, step names, warnings and the German checklist live in one translations file,
so switching language is instant and a test fails if a German string is missing. Descriptions can
be written in either language: the multilingual embedding model and the LLM handle German input,
and the reasoning comes back in the selected language. **Quoted law stays in the original
English**, with a note in German mode, because a machine-translated quote could no longer be
verified against the text.

## 12. Constraints that shaped the design

Free tools only: open-weight models, Groq's free tier (8,000 tokens a minute, 200,000 a day), and
a laptop without a GPU. That pushed towards small CPU models, short prompts, a resumable
evaluation, and code instead of model calls wherever a rule would do. It's a good habit for
production too.

---

## Likely interview questions

**Why not just fine-tune a classifier?** Labels alone don't give citations, and the Act's
categories hinge on exceptions (fraud detection, safety reasons) that a small labelled set can't
teach. Retrieval plus explicit checks keeps every decision traceable to the text.

**How do you know it works?** A 30-case evaluation against two baselines, retrieval measured
separately, and unit tests for parser, verifier, rules and API. I'd show the per-case errors, not
only the averages.

**What is the biggest weakness?** Verification checks grounding, not legal interpretation, and
the labels come from one non-lawyer. Next steps: have a lawyer review the labels, add an
interpretation check per prohibited point (each condition as a separate yes/no), and cover
Article 2 scope exclusions and GPAI obligations.

**What would change in production?** The Official Journal text instead of the Parliament version,
a paid or self-hosted model for capacity, logging and monitoring of verification failures, caching
of repeated descriptions, and a human-review step for "unclear" results.

**What did you learn?** Measure before tuning (the reranker), design retrieval failure out where
the domain allows it (closed lists), and keep the model's job as small as possible: it reads and
judges; code cites, scores and lists duties.
