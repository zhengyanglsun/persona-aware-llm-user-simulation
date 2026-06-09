# Statistical plan (Phase 1 + Phase 2 forward)

> This document is **frozen and hash-pinned before any LAUS reproduction run**. Any deviation post-hoc is recorded in a "deviations-from-plan" section in the final manuscript.

## 1. Pre-registration scope

- Phase-1 primary statistic: per-seed mean and sample standard deviation of MRR, nDCG@5, nDCG@10 on the real-only NRMS-supervised baseline across 5 seeds on MIND. Used to derive the gate tolerance window.
- Phase-1 gate statistic: per-seed mean of MRR, nDCG@5, nDCG@10 on the LAUS reproduction (10 seeds MIND, 5 seeds Adressa / EB-NeRD), compared to Park 2025 Table 2 point estimates within the tolerance window.
- Phase-2 primary endpoint: paired ΔMRR between condition C4 (Persona-LAUS full) and condition C2 (LAUS reproduction) on **MIND**, **L5b regime** (real + synthetic augmentation).
- Phase-2 secondary endpoints: ΔMRR, ΔnDCG@5, ΔnDCG@10 across {L5a, L5b} × {MIND, Adressa, EB-NeRD} for all C∈{C3, C4, C5, C6, C7, C9, C10} vs C2.
- Phase-2 fidelity primary: paired ΔJS-divergence on category distribution (lower more realistic) between C4 and C2 simulated histories vs held-out real impression-clicked distribution on MIND.
- Phase-2 fidelity secondary: JS on source, length-stratified categories, time-of-day; topic entropy; intra-user repetition rate.
- Phase-2 controllability (L3): Spearman ρ between the requested bin of each of the seven behavior controls and the realized statistic of the simulated history, per control.

## 2. Tolerance window for the Phase-1 reproduction gate

`tolerance = max(2 * σ_real, 0.005)` per metric, where `σ_real` is the sample standard deviation across 5 seeds of the real-only NRMS-supervised baseline on the corresponding dataset.

- Frozen and hash-pinned **before** any LAUS run.
- Recorded numerically per dataset in `endpoints_lock.json` after the baseline run completes.
- A gate row passes iff the reproduced per-seed mean lies within `[park_value − tolerance, park_value + tolerance]` for **all three** metrics (MRR, nDCG@5, nDCG@10), AND the direction-of-effect ordering Park reports holds.

## 3. Seed allocation

| Dataset | Seeds | Source |
|---|---|---|
| MIND headline (real-only baseline, all LAUS rows) | 10: {0, 1, 2, 3, 4, 5, 6, 7, 8, 9} | this plan |
| MIND ablations (T=1, random-only) | 5: {0, 1, 2, 3, 4} | this plan |
| Adressa (all rows) | 5: {0, 1, 2, 3, 4} | this plan |
| EB-NeRD (all rows) | 5: {0, 1, 2, 3, 4} | this plan |
| Phase-2 robustness | 3: {100, 101, 102} | this plan |

Per-user seeds are derived as `seed_base + hash(user_id) mod 2**31`, so paired conditions at the same `seed_base` see the same candidate pools and permutations.

## 4. Statistical tests

| Comparison | Primary test | Companion | Correction | Effect size |
|---|---|---|---|---|
| Persona-LAUS C4 vs LAUS C2 on primary endpoint | paired t-test | Wilcoxon signed-rank | Holm–Bonferroni across family {C3, C4, C5, C6, C7, C9, C10} vs C2 on primary endpoint | Cohen d_z + bootstrap 95 % CI of median Δ (10,000 resamples) |
| Persona-LAUS family vs C2 on secondary endpoints | paired t-test | Wilcoxon | Benjamini–Hochberg FDR α=0.05 | Cohen d_z |
| Fidelity primary (ΔJS on MIND, C4 vs C2) | paired t-test | Wilcoxon | Holm–Bonferroni within fidelity family | Cohen d_z |
| Controllability (L3, per control) | Spearman ρ | Kendall τ | Bonferroni across the seven controls | ρ point estimate + 95 % bootstrap CI |

## 5. Practical-significance threshold

ΔMRR ≥ **0.005** is the practical-significance threshold for the primary endpoint. Differences below this floor are reported as "not practically significant" regardless of statistical significance. The threshold is fixed before any result is computed and motivated by the magnitude of inter-method gaps in Park 2025 Table 2.

## 6. Per-cell reporting template

For every cell in every result table:

> mean ± std (95 % CI; n=`seeds`; paired-t p=`p_t`; Holm-adj p=`p_holm`; Wilcoxon p=`p_w`; Cohen d_z=`d_z`; bootstrap median Δ 95 % CI = `[lo, hi]`; per-seed values in §S-Table-X)

## 7. Power

- 10 seeds on MIND headline → paired-t detectable d_z ≈ 0.95 at α=0.05, 80 % power.
- 5 seeds on Adressa / EB-NeRD → detectable d_z ≈ 1.40.
- Power reported in the paper. Inconclusive findings reported as inconclusive.

## 8. Anti-cherry-picking rules

- No best-seed reporting anywhere.
- All raw per-seed metrics in supplementary CSV (`artifacts/_public/per_seed_metrics.csv`).
- The abstract reports the pre-registered primary endpoint regardless of outcome.
- If the primary endpoint fails, the abstract says so. The paper's headline becomes the negative / inconclusive finding.

## 9. Pre-registration hash

This file is committed in advance of any LAUS run. Its SHA-256 is recorded in `endpoints_lock.json` as `statistical_plan_sha`. After freezing, the only permitted edits are clarifications that do not change endpoints, tests, corrections, thresholds, seed counts, or tolerance rule. Any substantive change opens a new pre-registration round and is logged as a deviation in the manuscript.
