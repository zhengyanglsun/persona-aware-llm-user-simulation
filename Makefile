# Task runner for Phase-1 paper-based independent reproduction of Park 2025 LAUS.
# Phase-2 (Persona-LAUS) targets exist as stubs that refuse to run.

.PHONY: help setup lock format lint typecheck test test-unit test-integration test-regression \
        download-mind download-adressa download-ebnerd \
        ingest-mind ingest-adressa ingest-ebnerd \
        verify-pool-mind verify-pool-adressa verify-pool-ebnerd \
        freeze-plan baseline-mind-real-dry-run \
        baseline-mind-real \
        simulate-mind-random simulate-mind-contriever \
        train-mind-from-sim \
        ablate-mind-t1 ablate-mind-randomonly \
        gate-mind gate-adressa gate-ebnerd \
        report-mind report-adressa report-ebnerd \
        reproduce-mind freeze-env clean-artifacts \
        simulate-persona sweep-persona

help:
	@echo "Phase-1 paper-based reproduction targets:"
	@echo "  setup                 - install dev environment"
	@echo "  lock                  - regenerate requirements.lock via pip-compile"
	@echo "  format / lint / typecheck / test  - quality gates"
	@echo "  download-{mind|adressa|ebnerd}    - fetch + SHA-256 verify dataset"
	@echo "  ingest-{mind|adressa|ebnerd}      - parquet conversion"
	@echo "  verify-pool-{mind|adressa|ebnerd} - article-separation check"
	@echo "  baseline-mind-real    - real-only NRMS supervised baseline (5 seeds); FREEZES tolerance"
	@echo "  simulate-mind-{random|contriever}  - LAUS simulator (Phase 1)"
	@echo "  train-mind-from-sim   - NRMS-KL trainer (Phase 1)"
	@echo "  ablate-mind-{t1|randomonly}        - Park 2025 ablation rows"
	@echo "  gate-{mind|adressa|ebnerd}         - run reproduction gate check"
	@echo "  report-{mind|adressa|ebnerd}       - markdown summary report per dataset"
	@echo "  reproduce-mind RUN_ID=...          - byte-level re-run of a stored MIND run"
	@echo "  freeze-env / clean-artifacts       - housekeeping"
	@echo ""
	@echo "Phase-2 targets (DISABLED until MIND gate passes):"
	@echo "  simulate-persona / sweep-persona"

setup:
	pip install -e .[dev]

lock:
	pip-compile --generate-hashes --output-file=requirements.lock pyproject.toml

format:
	ruff format src tests

lint:
	ruff check src tests

typecheck:
	mypy src

test: test-unit
	@echo "Default 'test' runs unit suite only. Use test-integration / test-regression explicitly."

test-unit:
	pytest tests/unit -m "not ad_hoc and not phase2" -q

test-integration:
	pytest tests/integration -m "not ad_hoc and not phase2" -q

test-regression:
	pytest tests/regression -q

# ----- Data ingest -----

download-mind:
	bash scripts/download_mind.sh

download-adressa:
	bash scripts/download_adressa.sh

download-ebnerd:
	bash scripts/download_ebnerd.sh

ingest-mind:
	paus ingest --dataset mind

ingest-adressa:
	paus ingest --dataset adressa

ingest-ebnerd:
	paus ingest --dataset ebnerd

verify-pool-mind:
	paus verify-pool --dataset mind

verify-pool-adressa:
	paus verify-pool --dataset adressa

verify-pool-ebnerd:
	paus verify-pool --dataset ebnerd

# ----- Real-only NRMS supervised baseline (Phase-1 step 5) -----

freeze-plan:
	paus freeze-plan

baseline-mind-real-dry-run:
	@echo "Dry-run pre-flight check for the MIND real-only baseline."
	paus train --config configs/trainer/nrms_supervised_real.yaml --dataset mind --seeds 0,1,2,3,4 --dry-run

baseline-mind-real:
	@echo "Running 5-seed NRMS-supervised real-only baseline on MIND."
	@echo "This FREEZES the gate tolerance window. Do not interrupt mid-run."
	paus train --config configs/trainer/nrms_supervised_real.yaml --dataset mind --seeds 0,1,2,3,4

# ----- Simulator runs (Phase 1) -----

simulate-mind-random:
	paus simulate --config configs/simulator/laus_random.yaml --dataset mind

simulate-mind-contriever:
	paus simulate --config configs/simulator/laus_contriever.yaml --dataset mind

train-mind-from-sim:
	paus train --config configs/trainer/nrms_kl_from_laus.yaml --dataset mind

ablate-mind-t1:
	paus simulate --config configs/simulator/laus_t1_ablation.yaml --dataset mind

ablate-mind-randomonly:
	paus simulate --config configs/simulator/laus_random_only_ablation.yaml --dataset mind

# ----- Gate evaluation -----

gate-mind:
	paus gate --dataset mind

gate-adressa:
	paus gate --dataset adressa

gate-ebnerd:
	paus gate --dataset ebnerd

# ----- Reporting -----

report-mind:
	paus report --dataset mind

report-adressa:
	paus report --dataset adressa

report-ebnerd:
	paus report --dataset ebnerd

# ----- Repro + housekeeping -----

reproduce-mind:
	@if [ -z "$(RUN_ID)" ]; then echo "Usage: make reproduce-mind RUN_ID=<run_id>"; exit 2; fi
	paus reproduce --run-id $(RUN_ID)

freeze-env:
	bash scripts/freeze_env.sh

clean-artifacts:
	@echo "Refusing to delete artifacts/ automatically. To clean, run: rm -rf artifacts/*"

# ----- Phase-2 stubs -----

simulate-persona:
	@echo "Phase 2 — not yet enabled. Phase-1 reproduction gate must pass first."
	@exit 1

sweep-persona:
	@echo "Phase 2 — not yet enabled. Phase-1 reproduction gate must pass first."
	@exit 1
