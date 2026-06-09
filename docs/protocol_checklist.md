# Phase-1 protocol checklist — paper-based independent reproduction of Park 2025 LAUS

> Source paper: Choongwon Park. 2025. *LLM as User Simulator: Towards Training News Recommender without Real User Interactions.* SIGIR '25. DOI 10.1145/3726302.3730224.
>
> Reproduction stance: **paper-based and independent**. No author contact, no external code search, no external supplementary material. Every unspecified detail is logged in `implementation_assumptions.md`.
>
> Naming rule: pre-gate → "a paper-based independent reproduction attempt of Park 2025 LAUS"; post-gate → "a faithful paper-based reproduction of Park 2025 LAUS (gate passed YYYY-MM-DD)".

## Legend
- ✓ explicitly stated in Park 2025 → cite section/table/figure
- ◐ stated but ambiguous → row in `implementation_assumptions.md`
- ✗ not stated → row in `implementation_assumptions.md`

## 1. Data

| Item | Park ref | Status | Resolution |
|---|---|---|---|
| MIND news pool for simulation = MINDlarge news | §4.1 Datasets / Table 1 | ✓ | — |
| MIND supervised training set = MINDsmall-train | §4.1 | ✓ | — |
| MIND evaluation set = MINDsmall-dev | §4.1 | ✓ | — |
| Adressa source = Adresseavisen, Adressa-oneweek | §4.1 | ✓ | — |
| Adressa preprocessing per Yi et al. 2024 (ref [39]) | §4.1 | ◐ | `implementation_assumptions.md` A57 |
| EB-NeRD train = EB-NeRD-small-train | §4.1 | ✓ | — |
| EB-NeRD eval = EB-NeRD-small-validation | §4.1 | ✓ | — |
| Simulation pool ∩ evaluation articles = ∅ | §4.1 | ✓ | enforced in `src/data/pool_separation.py` |
| Held-out evaluation article-ID list | §4.1 | ◐ | derived deterministically from split files; checksum logged |

## 2. Simulator

| Item | Park ref | Status | Resolution |
|---|---|---|---|
| LLM = Llama-3.1-70B | §3, §4.1 Implementation | ✓ | variant ambiguity → A01 |
| Serving framework | not stated | ✗ | A02 |
| Quantization | not stated | ✗ | A04 (ROBUSTNESS TARGET) |
| L = 20 candidates | §3, §4.1 | ✓ | — |
| T = 3 permutations | §3, §4.1 | ✓ | — |
| M = 25 max simulated history | §4.1 | ✓ | — |
| 10,000 simulated users / dataset | §4.1 | ✓ | — |
| Random candidate sampling | §3 Candidate Sampling | ✓ | — |
| Contriever retrieval | §3 Candidate Sampling, ref [12] | ✓ | checkpoint ambiguity → A17 |
| Both strategies ablated in Park Table 2 ("− RCS") | Table 2 | ✓ | — |
| Single-token probability decoding (FIRST, ref [22]) | §3 LLM Inference | ✓ | softmax restriction → A15 |
| Identifier-letter mapping for L=20 | §4.1 ("L=20 ≤ 26 alphabet letters" note) | ◐ | A11 (default A..T) |
| Per-permutation arithmetic mean p_{i,j} = (1/T) Σ p^{(t)}_{i,j} | §3 LLM Inference | ✓ | — |
| Next-click sampling from averaged P_i | §3 LLM Inference | ◐ | temperature unspecified → A28 (default 1.0) |
| Prompt template (Figure 1) | Fig. 1 | ◐ | reconstruction → A31; pinned in `src/prompt/templates.py` |
| Per-user starting history | not stated | ✗ | A38 |
| Simulated-user selection (which 10k) | not stated | ✗ | A37 |

## 3. Downstream recommender

| Item | Park ref | Status | Resolution |
|---|---|---|---|
| Architecture = NRMS (ref [34]) | §3.2 Training News Recommender | ✓ | impl reference → A40–A44 |
| News encoder = DistilBERT (ref [23]) | §3.2 / §4.1 | ✓ | checkpoint per language → A46 |
| Loss = KL(P_target ‖ P_predicted) | §3.2 KL Eq. | ✓ | direction sanity-test → A48 / T-15 |
| Batch size = 64 | §4.1 | ✓ | — |
| Learning rate = 5e-5 | §4.1 | ✓ | — |
| Optimizer = AdamW | §4.1 | ✓ | — |
| Early stopping: 3 epochs without val-loss improvement | §4.1 | ✓ | — |
| Validation split fraction = "a portion" | §4.1 | ◐ | A51 (default 5%) |
| NRMS hyperparameters (heads, dim, dropout, history cap, max title length) | not stated | ◐ | A40–A47 |
| DistilBERT freezing | not stated | ◐ | A45 (default unfrozen) |

## 4. Evaluation

| Item | Park ref | Status | Resolution |
|---|---|---|---|
| Metrics = MRR, nDCG@5, nDCG@10, latency (ms/rec) | Table 2 | ✓ | — |
| Per-cell repetitions / seeds | not stated | ✗ | gate uses 10 (MIND) / 5 (Adressa, EB-NeRD) |
| Confidence intervals | not reported in Park | ✗ | we report mean ± std + 95% bootstrap CI |
| Significance tests | not reported in Park | ✗ | paired t + Wilcoxon; see `statistical_plan.md` |

## 5. Phase-1 step-by-step (mirrors plan §6)

| Step | Description | Status | Run ids |
|---|---|---|---|
| 1 | Environment setup + lock | scaffold ready (pyproject + environment.yml + Makefile); user runs `make setup` on the target host | — |
| 2 | MIND download + SHA-256 | script wired (`scripts/download_mind.sh` reads URLs + SHA pins from `configs/datasets/mind.yaml`); URLs / SHA pins still null | — |
| 3 | MIND parquet ingest | implemented (`paus ingest --dataset mind`); blocked by step 2 | — |
| 4 | MIND article-separation check | implemented (`paus verify-pool --dataset mind`); blocked by step 3 | — |
| 5 | Real-only NRMS baseline; freeze tolerance | trainer + CLI + freeze hook implemented; pre-flight gates (plan-SHA, pool-separation, run-dir collision, tolerance-not-frozen) wired; blocked by step 4 + freeze-plan + GPU env | — |
| 6 | Implement candidate samplers | random sampler functional; Contriever index + retriever skeletons | — |
| 7 | Implement permutation generator | functional | — |
| 8 | Implement prompt renderer; pin template SHA | template pinned (`park2025_fig1_reconstruction_v1`); renderer skeleton | — |
| 9 | Implement LLM client + first-token decoder | restricted_softmax functional; vLLM client + extractor + parity skeletons | — |
| 10 | Implement simulator main loop | skeleton | — |
| 11 | MIND dry run, random sampler | not started | — |
| 12 | MIND dry run, Contriever sampler | not started | — |
| 13 | NRMS-KL trainer dry run | not started | — |
| 14 | Full MIND LAUS reproduction (10 seeds) | not started | — |
| 15 | MIND ablations T=1, random-only (5 seeds each) | not started | — |
| 16 | MIND gate evaluation | not started | — |
| 17 | (Gate-pass) MIND bundle + lock | not started | — |
| 18 | (Gate-fail) diagnostic loop ≤2 rounds | not started | — |
| 19 | Adressa repeat | not started | — |
| 20 | EB-NeRD repeat | not started | — |
| 21 | Phase-1 close-out | not started | — |

## 5b. Pre-flight workflow before `make baseline-mind-real`

```sh
# 1. install dev environment (Python 3.11+ on the target host)
make setup
make lock

# 2. fetch + SHA-pin MIND archives
#    First run: --allow-unpinned prints the SHAs; paste them into configs/datasets/mind.yaml.
bash scripts/download_mind.sh --allow-unpinned   # records SHA on first run
bash scripts/download_mind.sh                    # second run: hard-verify pinned SHAs

# 3. parquet ingest + row-count cross-check vs Park 2025 Table 1
paus ingest --dataset mind

# 4. article-separation check
paus verify-pool --dataset mind

# 5. record statistical_plan.md SHA (pre-registration anchor)
paus freeze-plan

# 6. dry-run the baseline command — confirms all guards pass
make baseline-mind-real-dry-run

# 7. (after explicit user approval) the real run that freezes the gate tolerance
# make baseline-mind-real
```

## 6. Gate criteria (must all pass before naming upgrade)

- G-1 MIND row matches Park within tolerance on MRR / nDCG@5 / nDCG@10. Park: 0.3140 / 0.3442 / 0.4023.
- G-2 Adressa row matches Park within tolerance. Park: 0.3611 / 0.3715 / 0.4431.
- G-3 EB-NeRD row matches Park within tolerance. Park: 0.3456 / 0.3816 / 0.4598.
- G-4 Ablation direction-of-effect: removing RCS and removing permutations each degrade metrics on all three datasets; magnitude within ±50 % of Park's reported delta; sign must agree.
- G-5 Park "LAUS + Supervised" row reproduced within tolerance on at least MIND.
- G-6 Independent re-runs at non-overlapping seeds reproduce primary numbers within ±1 × measured σ.
- G-7 `deviations.md` finalized with every ◐/✗ resolved.

Tolerance is `max(2σ_real, 0.005)` per metric where σ_real is measured at step 5; frozen and hash-pinned in `statistical_plan.md` and `endpoints_lock.json` before any LAUS run.
