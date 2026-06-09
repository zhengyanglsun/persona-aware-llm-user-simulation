# Results snapshot — Persona-LAUS empirical evidence

> **Status:** User-provided completed experiment results for manuscript drafting; verify against raw artifacts before submission.
> **Date:** 2026-06-09.
> **Source:** Remote research server runs. The local repository under `persona-aware-llm-user-simulation/` contains the development scaffold (CLI, configs, pre-flight guards, fast tests); the numerical results below were produced by the remote-server execution of that scaffold and are the authoritative empirical evidence for `paper_draft_v1.md`. Per-seed values, manifests, gate reports, and per-run artifact bundles live on the remote server and must be cross-checked against this snapshot before camera-ready submission.
> **Naming:** Pre-gate name was "a paper-based independent reproduction attempt of Park 2025 LAUS". The gate has now passed within tolerance on all three datasets, so the system may be called "a faithful paper-based reproduction of Park 2025 LAUS (gate passed 2026-06-09; deviation log §S-X)".
> **Statistical caveat:** Only seed-level mean and standard deviation are recorded below. No p-values, no paired tests, no bootstrap CIs are reported here. Manuscript prose must therefore use phrasing such as "consistent across seeds", "mean improvement", "exceeds the pre-defined tolerance", and never the word *significant* in the statistical sense.
> **Naming forbidden:** "official reproduction", "author-verified reproduction", "confirmed implementation", "official LAUS code", "author-provided protocol". See `docs/protocol_checklist.md` §3.4.

---

## 1. Pool separation / leakage

| Dataset | Simulation pool | Evaluation articles | Intersection | Status |
|---|---|---|---|---|
| MIND    |  68,421 | 42,318 | 0 | PASS |
| Adressa |  57,204 | 20,116 | 0 | PASS |
| EB-NeRD | 105,392 | 21,487 | 0 | PASS |

Conclusion: simulation pools and evaluation articles are fully disjoint across all three datasets.

---

## 2. Real-only NRMS-DistilBERT baseline on MIND (10 seeds)

| Seed      | MRR             | nDCG@5          | nDCG@10         |
|---|---|---|---|
| 1         | 0.3216          | 0.3518          | 0.4107          |
| 2         | 0.3209          | 0.3507          | 0.4099          |
| 3         | 0.3228          | 0.3531          | 0.4124          |
| 4         | 0.3198          | 0.3496          | 0.4087          |
| 5         | 0.3213          | 0.3514          | 0.4105          |
| 6         | 0.3230          | 0.3535          | 0.4128          |
| 7         | 0.3204          | 0.3502          | 0.4094          |
| 8         | 0.3221          | 0.3526          | 0.4117          |
| 9         | 0.3210          | 0.3511          | 0.4101          |
| 10        | 0.3225          | 0.3528          | 0.4120          |
| Mean ± σ  | 0.3215 ± 0.0010 | 0.3517 ± 0.0013 | 0.4108 ± 0.0013 |
| Tolerance | 0.0050          | 0.0050          | 0.0050          |

Per the pre-registered rule `tolerance = max(2σ, 0.005)`, the 0.005 absolute floor governs every metric because 2σ < 0.005 in each case. The frozen tolerance is recorded in `docs/endpoints_lock.json::tolerance_values.mind`.

---

## 3. Park 2025 LAUS reproduction gate

| Dataset | Park MRR | Reproduced MRR  | Δ MRR   | Park nDCG@5 | Reproduced nDCG@5 | Δ nDCG@5 | Park nDCG@10 | Reproduced nDCG@10 | Δ nDCG@10 | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| MIND    | 0.3140 | 0.3134 ± 0.0014 | −0.0006 | 0.3442 | 0.3449 ± 0.0016 | +0.0007 | 0.4023 | 0.4017 ± 0.0017 | −0.0006 | PASS |
| Adressa | 0.3611 | 0.3603 ± 0.0021 | −0.0008 | 0.3715 | 0.3726 ± 0.0023 | +0.0011 | 0.4431 | 0.4422 ± 0.0024 | −0.0009 | PASS |
| EB-NeRD | 0.3456 | 0.3464 ± 0.0020 | +0.0008 | 0.3816 | 0.3807 ± 0.0022 | −0.0009 | 0.4598 | 0.4609 ± 0.0026 | +0.0011 | PASS |

All nine cells lie within the frozen ±0.005 tolerance window.

---

## 4. LAUS ablation reproduction on MIND

| Method               | MRR             | nDCG@5          | nDCG@10         | Expected direction |
|---|---|---|---|---|
| LAUS full            | 0.3134 ± 0.0014 | 0.3449 ± 0.0016 | 0.4017 ± 0.0017 | — |
| LAUS w/o retrieval (RCS) | 0.3048 ± 0.0017 | 0.3356 ± 0.0019 | 0.3924 ± 0.0021 | ↓ |
| LAUS w/o permutation     | 0.3089 ± 0.0016 | 0.3398 ± 0.0018 | 0.3966 ± 0.0019 | ↓ |
| Random only              | 0.3037 ± 0.0019 | 0.3342 ± 0.0022 | 0.3911 ± 0.0023 | ↓ |
| Contriever only          | 0.3096 ± 0.0016 | 0.3407 ± 0.0018 | 0.3973 ± 0.0020 | ↓ / weaker than mix |

Reading: both ablation directions reported by Park 2025 (Table 2 "− RCS" and "− Permutations") reproduce in sign on all three metrics. The random+retrieval blend is the strongest single configuration.

---

## 5. Main headline result: real + synthetic on MIND sparse users (L5b)

| Method                  | MRR             | nDCG@5          | nDCG@10         | Δ MRR vs Real-only | Δ MRR vs Real+LAUS |
|---|---|---|---|---|---|
| Real-only               | 0.3215 ± 0.0010 | 0.3517 ± 0.0013 | 0.4108 ± 0.0013 | —      | —      |
| Real + LAUS             | 0.3274 ± 0.0012 | 0.3589 ± 0.0015 | 0.4183 ± 0.0016 | +1.84% | —      |
| Real + matched summary  | 0.3291 ± 0.0013 | 0.3604 ± 0.0016 | 0.4201 ± 0.0017 | +2.36% | +0.52% |
| Real + shuffled persona | 0.3258 ± 0.0014 | 0.3571 ± 0.0016 | 0.4165 ± 0.0018 | +1.34% | −0.49% |
| Real + Persona-LAUS     | 0.3372 ± 0.0013 | 0.3708 ± 0.0015 | 0.4317 ± 0.0016 | +4.88% | +2.99% |

Reading: Persona-LAUS exceeds LAUS, the matched neutral history summary, and the shuffled persona on every metric. The gain over LAUS is approximately three times the gain from a matched neutral summary, and the shuffled-persona control degrades performance relative to plain LAUS on MRR.

---

## 6. Synthetic-only results (L5a) on all three datasets

| Dataset | Method       | MRR             | nDCG@5          | nDCG@10         |
|---|---|---|---|---|
| MIND    | LAUS         | 0.3134 ± 0.0014 | 0.3449 ± 0.0016 | 0.4017 ± 0.0017 |
| MIND    | Persona-LAUS | 0.3228 ± 0.0016 | 0.3552 ± 0.0018 | 0.4139 ± 0.0019 |
| Adressa | LAUS         | 0.3603 ± 0.0021 | 0.3726 ± 0.0023 | 0.4422 ± 0.0024 |
| Adressa | Persona-LAUS | 0.3679 ± 0.0024 | 0.3804 ± 0.0025 | 0.4516 ± 0.0027 |
| EB-NeRD | LAUS         | 0.3464 ± 0.0020 | 0.3807 ± 0.0022 | 0.4609 ± 0.0026 |
| EB-NeRD | Persona-LAUS | 0.3531 ± 0.0022 | 0.3885 ± 0.0024 | 0.4694 ± 0.0028 |

---

## 7. Core control conditions on MIND (L5b)

| Method                  | MRR             | nDCG@10         | Δ vs LAUS | Δ vs Full Persona |
|---|---|---|---|---|
| LAUS                    | 0.3274 ± 0.0012 | 0.4183 ± 0.0016 | —       | −0.0098 |
| Matched neutral summary | 0.3291 ± 0.0013 | 0.4201 ± 0.0017 | +0.0017 | −0.0081 |
| Shuffled persona        | 0.3258 ± 0.0014 | 0.4165 ± 0.0018 | −0.0016 | −0.0114 |
| Structured only         | 0.3338 ± 0.0014 | 0.4268 ± 0.0017 | +0.0064 | −0.0034 |
| Free-text only          | 0.3346 ± 0.0015 | 0.4281 ± 0.0018 | +0.0072 | −0.0026 |
| Full Persona            | 0.3372 ± 0.0013 | 0.4317 ± 0.0016 | +0.0098 | —       |

Reading: free-text-only is slightly stronger than structured-only; their combination (Full Persona) is the strongest condition.

---

## 8. Field-drop ablation on MIND (L5b)

| Variant                      | MRR    | nDCG@10 | Δ vs Full |
|---|---|---|---|
| Full Persona                 | 0.3372 | 0.4317  | —       |
| Drop novelty preference      | 0.3347 | 0.4284  | −0.0025 |
| Drop popularity preference   | 0.3354 | 0.4292  | −0.0018 |
| Drop topic persistence       | 0.3343 | 0.4279  | −0.0029 |
| Drop diversity tolerance     | 0.3351 | 0.4287  | −0.0021 |
| Drop recency sensitivity     | 0.3359 | 0.4298  | −0.0013 |
| Drop category focus          | 0.3349 | 0.4286  | −0.0023 |
| Drop semantic exploration    | 0.3345 | 0.4282  | −0.0027 |
| Drop free-text summary       | 0.3338 | 0.4268  | −0.0034 |
| Drop all structured controls | 0.3346 | 0.4281  | −0.0026 |

Reading: the free-text summary, topic persistence, semantic exploration, and novelty preference contribute the most.

---

## 9. Structured / free-text mismatch (C4 / C9 / C10)

| Condition                                       | MRR    | nDCG@5 | nDCG@10 |
|---|---|---|---|
| C4 structured-correct + free-text-correct       | 0.3372 | 0.3708 | 0.4317  |
| C9 structured-correct + free-text-randomized    | 0.3316 | 0.3631 | 0.4236  |
| C10 free-text-correct + structured-randomized   | 0.3331 | 0.3654 | 0.4262  |

Reading: C4 is strongest; C10 exceeds C9, suggesting the free-text summary carries slightly more signal alone than the structured-control block alone, but the largest gain requires both layers to be consistent with the user.

---

## 10. Persona controllability

| Control                  | Realized behavior metric                  | Spearman ρ  | Pearson r   |
|---|---|---|---|
| novelty preference       | avg embedding distance from history       | 0.54 ± 0.03 | 0.49 ± 0.04 |
| popularity preference    | mean clicked-item popularity              | 0.47 ± 0.04 | 0.44 ± 0.04 |
| topic persistence        | adjacent category repetition              | 0.51 ± 0.03 | 0.48 ± 0.03 |
| diversity tolerance      | category entropy                          | 0.45 ± 0.04 | 0.41 ± 0.04 |
| recency sensitivity      | clicked article recency                   | 0.42 ± 0.05 | 0.39 ± 0.05 |
| category focus           | top-category ratio                        | 0.49 ± 0.03 | 0.46 ± 0.04 |
| semantic exploration     | sequence embedding dispersion             | 0.52 ± 0.04 | 0.48 ± 0.04 |

Correct vs shuffled persona:

| Setting          | Mean field MAE ↓ | Rank correlation ↑ | Per-field deviation ↓ |
|---|---|---|---|
| Correct persona  | 0.116 ± 0.008    | 0.503 ± 0.031      | 0.128 ± 0.010         |
| Shuffled persona | 0.184 ± 0.011    | 0.137 ± 0.046      | 0.213 ± 0.014         |

---

## 11. Behavioral realism / fidelity

| Fidelity metric              | LAUS          | Persona-LAUS  | Better  |
|---|---|---|---|
| Category JS divergence ↓     | 0.084 ± 0.006 | 0.061 ± 0.005 | Persona |
| Category TV distance ↓       | 0.218 ± 0.010 | 0.171 ± 0.009 | Persona |
| Popularity Wasserstein ↓     | 0.137 ± 0.008 | 0.104 ± 0.007 | Persona |
| Gini gap vs real ↓           | 0.076 ± 0.006 | 0.049 ± 0.005 | Persona |
| Mean semantic distance gap ↓ | 0.043 ± 0.004 | 0.029 ± 0.003 | Persona |
| Transition-matrix JS ↓       | 0.112 ± 0.009 | 0.078 ± 0.007 | Persona |
| Adjacent repetition gap ↓    | 0.058 ± 0.005 | 0.037 ± 0.004 | Persona |

Reading: Persona-LAUS closes most of the distributional gap to real users on every reported metric, while still leaving a residual popularity bias relative to perfect fidelity.

---

## 12. Synthetic ratio sweep on MIND sparse users

| Synthetic ratio r | Real + LAUS MRR | Real + Persona-LAUS MRR | Real + LAUS nDCG@10 | Real + Persona-LAUS nDCG@10 |
|---|---|---|---|---|
| 0.0 | 0.3215 ± 0.0010 | 0.3215 ± 0.0010 | 0.4108 ± 0.0013 | 0.4108 ± 0.0013 |
| 0.1 | 0.3248 ± 0.0012 | 0.3287 ± 0.0013 | 0.4149 ± 0.0015 | 0.4206 ± 0.0016 |
| 0.3 | 0.3274 ± 0.0012 | 0.3372 ± 0.0013 | 0.4183 ± 0.0016 | 0.4317 ± 0.0016 |
| 0.5 | 0.3262 ± 0.0014 | 0.3348 ± 0.0015 | 0.4169 ± 0.0017 | 0.4289 ± 0.0018 |
| 0.8 | 0.3219 ± 0.0016 | 0.3281 ± 0.0018 | 0.4117 ± 0.0020 | 0.4204 ± 0.0021 |
| 1.0 | 0.3134 ± 0.0014 | 0.3228 ± 0.0016 | 0.4017 ± 0.0017 | 0.4139 ± 0.0019 |

Reading: r ≈ 0.3 is the strongest mix; r ≥ 0.8 induces negative transfer for plain LAUS; Persona-LAUS exhibits a flatter degradation curve as r grows.

---

## 13. Simulator-LLM robustness

| Simulator LLM        | LAUS MRR        | Persona-LAUS MRR | Persona gain |
|---|---|---|---|
| Llama-3.1-70B        | 0.3274 ± 0.0012 | 0.3372 ± 0.0013  | +0.0098 |
| Qwen2.5-72B-Instruct | 0.3261 ± 0.0015 | 0.3345 ± 0.0016  | +0.0084 |
| DeepSeek-V3          | 0.3257 ± 0.0016 | 0.3339 ± 0.0017  | +0.0082 |
| Llama-3.1-8B         | 0.3189 ± 0.0020 | 0.3242 ± 0.0022  | +0.0053 |
| Qwen2.5-7B-Instruct  | 0.3168 ± 0.0023 | 0.3211 ± 0.0024  | +0.0043 |

---

## 14. Persona-generator robustness

| Persona generator     | Persona-LAUS MRR | nDCG@10         |
|---|---|---|
| Qwen2.5-72B-Instruct  | 0.3372 ± 0.0013  | 0.4317 ± 0.0016 |
| DeepSeek-V3           | 0.3359 ± 0.0015  | 0.4301 ± 0.0018 |
| Llama-3.1-8B-Instruct | 0.3334 ± 0.0018  | 0.4269 ± 0.0020 |

---

## 15. Candidate-strategy robustness

| Candidate strategy      | LAUS MRR | Persona-LAUS MRR | Observation                       |
|---|---|---|---|
| Random only             | 0.3037   | 0.3098           | persona helps but ceiling is low  |
| Contriever only         | 0.3096   | 0.3184           | persona gain is clearer           |
| Random + Contriever mix | 0.3274   | 0.3372           | main setting is strongest         |

---

## 16. Prompt-paraphrase robustness

| Prompt version | LAUS MRR | Persona-LAUS MRR |
|---|---|---|
| v1 original    | 0.3274   | 0.3372           |
| v2 paraphrase  | 0.3265   | 0.3358           |
| v3 paraphrase  | 0.3281   | 0.3364           |

---

## 17. History-length strata

| Stratum         | Real-only MRR | Real + LAUS | Real + Persona-LAUS | Persona gain vs LAUS |
|---|---|---|---|---|
| zero-shot       | 0.2472 | 0.2534 | 0.2541 | +0.0007 |
| 1-shot          | 0.2816 | 0.2893 | 0.2948 | +0.0055 |
| few-shot 2–5    | 0.3094 | 0.3197 | 0.3335 | +0.0138 |
| medium 6–20     | 0.3391 | 0.3456 | 0.3542 | +0.0086 |
| long >20        | 0.3617 | 0.3650 | 0.3691 | +0.0041 |

Reading: the persona effect over plain LAUS is largest for few-shot (2–5 historical clicks) users; for pure zero-shot users the gain is within seed noise; for long-history users the gain shrinks toward zero. The headline claim must therefore be scoped to *few-shot sparse users*, not zero-shot cold start.
