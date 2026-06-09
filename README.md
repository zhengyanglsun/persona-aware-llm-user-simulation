# persona-aware-llm-user-simulation

> Phase-1 scaffold for a **paper-based independent reproduction of Park 2025 LAUS** ("LLM as User Simulator: Towards Training News Recommender without Real User Interactions", SIGIR '25), followed by a Phase-2 minimal prompt-only **Persona-LAUS** controlled extension.

## Current status

**Phase 1 — paper-based independent reproduction of Park 2025 LAUS.**
No persona work yet. No long experiments started. No external code, no author contact, no web search.

Reproduction stance: **"a paper-based independent reproduction attempt of Park 2025 LAUS"**, derived from the published SIGIR camera-reaffected paper only. All unspecified protocol details are documented in `docs/implementation_assumptions.md` with one of three labels: `PAPER-AMBIGUITY`, `IMPLEMENTATION ASSUMPTION`, or `ROBUSTNESS TARGET`. Naming is upgraded to **"a faithful paper-based reproduction of Park 2025 LAUS"** only after the acceptance gate passes (see `docs/protocol_checklist.md`).

## Layout

- `docs/` — protocol checklist, deviation log, statistical plan, endpoints lock, manifest schema, release policy.
- `configs/` — YAML configs; one config + one seed = one reproducible run.
- `src/` — implementation modules. `src/persona/` is reserved for Phase 2 (stubs raise `NotImplementedError`).
- `tests/` — unit / integration / regression suites.
- `scripts/` — operational helpers (dataset download with SHA-256 verification, vLLM server launch, environment freeze).
- `artifacts/` (gitignored) — per-run output directories + top-level registries.
- `data/raw/`, `data/processed/` (gitignored) — datasets.

## Phase-1 milestones

See `docs/protocol_checklist.md`. The short version:

1. Environment setup + lock.
2. MIND dataset download + SHA-256 verification + parquet ingest.
3. Article-separation check (simulation pool ∩ evaluation articles = ∅).
4. Real-only NRMS-supervised baseline (≥5 seeds) to measure σ and freeze the gate tolerance `max(2σ, 0.005)`.
5. Implement candidate samplers, permutation generator, prompt renderer, vLLM client + FIRST single-token decoder, simulator main loop, KL trainer.
6. Dry runs at 200 users on MIND with both candidate strategies.
7. Full LAUS reproduction on MIND (10 seeds, 10k users, both samplers, T=3 and T=1 ablations).
8. Gate evaluation vs Park 2025 Table 2.
9. Repeat for Adressa and EB-NeRD (5 seeds each).

## Pre-flight workflow

Before invoking `make baseline-mind-real`, follow the exact command sequence in
[`docs/protocol_checklist.md` §5b](docs/protocol_checklist.md). It covers
`make setup` → `download_mind.sh` (twice, to record then verify SHAs) →
`paus ingest --dataset mind` → `paus verify-pool --dataset mind` →
`paus freeze-plan` → `make baseline-mind-real-dry-run`. Each step has a
pre-flight gate that the trainer enforces; running them out of order will
refuse with an explicit error.

## Phase-2 (not started)

Persona-LAUS = Park 2025 LAUS reproduction + a single behavior-grounded persona block inserted into the simulator prompt. Persona is the **only** primary independent variable. Persona derived from training-visible click history by a *separate* persona-inference LLM (Qwen2.5-72B-Instruct primary; DeepSeek-V3 alternate; Llama-3.1-8B-Instruct fallback) — never by the main Llama-3.1-70B simulator. Persona is **not** a ground-truth psychological trait; it is a behavior projection.

## Source paper

Choongwon Park. 2025. *LLM as User Simulator: Towards Training News Recommender without Real User Interactions.* In Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '25), July 13–18, 2025, Padua, Italy. ACM. DOI: https://doi.org/10.1145/3726302.3730224

## License

License to be finalized before public release / artifact release. `pyproject.toml::project.license` is currently set to `TBD`; no LICENSE file is committed yet on purpose. Code-only release planned; raw dataset redistribution is constrained by MIND / Adressa / EB-NeRD licenses (see `docs/release_policy.yaml`).
