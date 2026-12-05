# Evaluation results

Model: `openai/gpt-oss-120b` (temperature 0), 19 labelled cases.

| System | Cases | Tier accuracy | ↳ hard cases | ↳ German | Role accuracy | Citation correctness | Hallucination rate | Tokens / case |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LLM only | 19 | 79% | 80% | 100% | 95% | 5% | 100% | 727 |
| Simple RAG | 19 | 84% | 60% | 100% | 100% | 84% | 0% | 1,887 |
| Full agent | 19 | 95% | 80% | 100% | 100% | 95% | 4% (before verification: 4%) | 7,375 |

- **Tier accuracy**: predicted risk tier equals the label. *Hard cases* are the
  edge cases (exceptions, two tiers at once, roles other than provider/deployer).
- **Role accuracy**: predicted role (provider, deployer, importer, distributor) equals the label.
- **Citation correctness**: share of cases where the system cites the provision that
  decides the case (e.g. Annex III(4) for CV screening).
- **Hallucination rate**: share of the citations shown to the user that are not grounded
  in the Act: the provision does not exist, or the quote is not in it. All systems are
  checked by the same code against the full text. For the agent, the rate before its
  verifier ran is shown too.
