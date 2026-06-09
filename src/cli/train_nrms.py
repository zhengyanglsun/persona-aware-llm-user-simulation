"""``paus train`` — NRMS-DistilBERT trainer (KL or supervised, per config).

Pre-flight gates (refused with a clear error):

1. ``docs/statistical_plan.md`` SHA must be recorded in ``docs/endpoints_lock.json``
   (run ``paus freeze-plan`` first).
2. ``docs/statistical_plan.md`` must not have changed since the recorded SHA.
3. For the dataset's pool-separation report to exist with status=ok
   (``data/processed/<dataset>/pool_separation_report.json``).
4. ``--seeds`` must be provided.
5. Per-seed run directory must not already exist (no silent overwrites).

For ``configs/trainer/nrms_supervised_real.yaml`` this command additionally:

6. Refuses if the dataset's tolerance is already frozen in
   ``docs/endpoints_lock.json`` and ``--allow-tolerance-overwrite`` was not passed.
   On success it derives ``max(2σ, 0.005)`` per metric across the seed list and
   freezes the value (the tolerance freeze is the side-effect that makes
   Phase-1 step 5 the "tolerance gate").
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any

import click

from ..analysis.plan_sha import assert_plan_sha_matches_current
from ..analysis.tolerance import (
    ToleranceFrozenError,
    derive_from_per_seed_metrics,
    freeze_in_endpoints_lock,
    load_frozen_tolerance,
)
from ..common.config import load_config
from ..common.hashing import sha256_bytes
from ..common.io import read_json, write_json
from ..common.manifest import write_manifest
from ..common.registry import append_row
from ..common.seeds import seed_everything
from ..data.pool_separation import assert_pool_separation_passed

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATASET_CONFIG_PATHS = {
    "mind": _REPO_ROOT / "configs" / "datasets" / "mind.yaml",
    "adressa": _REPO_ROOT / "configs" / "datasets" / "adressa.yaml",
    "ebnerd": _REPO_ROOT / "configs" / "datasets" / "ebnerd.yaml",
}
_NRMS_CONFIG_PATH = _REPO_ROOT / "configs" / "models" / "nrms_distilbert.yaml"
_ENDPOINTS_LOCK = _REPO_ROOT / "docs" / "endpoints_lock.json"
_STATISTICAL_PLAN = _REPO_ROOT / "docs" / "statistical_plan.md"
_REGISTRY_PATH = _REPO_ROOT / "artifacts" / "runs_registry.csv"
_ARTIFACTS_ROOT = _REPO_ROOT / "artifacts"


@click.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--dataset", required=True, type=click.Choice(["mind", "adressa", "ebnerd"]))
@click.option("--seeds", required=True, help="Comma-separated seed list, e.g. '0,1,2,3,4'")
@click.option(
    "--allow-tolerance-overwrite",
    is_flag=True,
    default=False,
    help="Allow overwriting an already-frozen tolerance. Requires manual entry in docs/deviations.md.",
)
@click.option(
    "--smoke",
    is_flag=True,
    default=False,
    help="Run a single small batch per seed, then stop. For test/CI; never use for the gate.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Validate guards and print the plan without launching training.",
)
def cmd(
    config_path: str,
    dataset: str,
    seeds: str,
    allow_tolerance_overwrite: bool,
    smoke: bool,
    dry_run: bool,
) -> None:
    """Train NRMS-DistilBERT (KL or supervised). Phase-1 step 5 / 13 / 14."""
    seed_list = _parse_seeds(seeds)
    if not seed_list:
        raise click.ClickException("--seeds must contain at least one integer seed.")

    trainer_cfg = load_config(config_path)
    trainer_id = str(trainer_cfg.get("trainer_id", ""))
    is_supervised = trainer_id == "nrms_supervised_real"

    # ---- pre-flight guards ------------------------------------------------
    try:
        recorded_sha = assert_plan_sha_matches_current(
            endpoints_lock_path=_ENDPOINTS_LOCK,
            plan_path=_STATISTICAL_PLAN,
        )
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e

    pool_report = _DATASET_CONFIG_PATHS[dataset]
    dataset_cfg = load_config(pool_report)
    pool_report_path = Path(dataset_cfg["paths"]["pool_separation_report"])
    try:
        assert_pool_separation_passed(pool_report_path)
    except (FileNotFoundError, RuntimeError) as e:
        raise click.ClickException(str(e)) from e

    if is_supervised and not allow_tolerance_overwrite:
        try:
            already = load_frozen_tolerance(
                endpoints_lock_path=_ENDPOINTS_LOCK, dataset=dataset
            )
            raise click.ClickException(
                f"Tolerance for {dataset} already frozen: {already}. "
                "Pass --allow-tolerance-overwrite only after recording the change in docs/deviations.md."
            )
        except RuntimeError:
            # Not frozen yet — fine, proceed.
            pass

    nrms_cfg = load_config(_NRMS_CONFIG_PATH)
    config_sha = sha256_bytes(Path(config_path).read_bytes())[:8]

    # Validate per-seed run dirs do not collide.
    planned_runs: list[dict[str, Any]] = []
    for seed in seed_list:
        run_id = _make_run_id(
            phase=1,
            dataset=dataset,
            condition=_condition_for_trainer(trainer_id),
            seed=seed,
            config_sha8=config_sha,
        )
        run_dir = _ARTIFACTS_ROOT / run_id
        if run_dir.exists():
            raise click.ClickException(
                f"Run directory already exists: {run_dir}. Refusing to overwrite. "
                "Pick a different seed or remove the directory deliberately."
            )
        planned_runs.append({"seed": seed, "run_id": run_id, "run_dir": run_dir})

    click.echo(
        f"[paus train] dataset={dataset} trainer={trainer_id} "
        f"seeds={seed_list} plan_sha={recorded_sha[:8]}.. "
        f"smoke={smoke} dry_run={dry_run}"
    )

    if dry_run:
        click.echo("Dry run — pre-flight guards passed; not launching training.")
        return

    # ---- per-seed training ------------------------------------------------
    per_seed_metrics: list[dict[str, float]] = []
    for plan in planned_runs:
        seed = plan["seed"]
        run_id = plan["run_id"]
        run_dir = plan["run_dir"]
        run_dir.mkdir(parents=True, exist_ok=True)

        # Snapshot config and seed.
        (run_dir / "config.yaml").write_text(
            Path(config_path).read_text(encoding="utf-8"), encoding="utf-8"
        )
        (run_dir / "config.sha").write_text(config_sha + "\n", encoding="utf-8")
        (run_dir / "seed.txt").write_text(f"{seed}\n", encoding="utf-8")

        seed_everything(seed)
        start = dt.datetime.now(dt.timezone.utc)

        try:
            from ..recommender import supervised_trainer

            result = supervised_trainer.train(
                config=trainer_cfg,
                dataset_config=dataset_cfg,
                nrms_config=nrms_cfg,
                seed=seed,
                run_dir=run_dir,
                smoke=smoke,
            )
        except ImportError as e:
            raise click.ClickException(
                f"Required runtime dependency missing: {e}. "
                "Install GPU extras with `pip install -e .[gpu]` on the GPU node."
            ) from e

        end = dt.datetime.now(dt.timezone.utc)
        wallclock = (end - start).total_seconds()

        metrics = result["metrics"]
        per_seed_metrics.append(metrics)

        manifest = {
            "run_id": run_id,
            "phase": 1,
            "condition": _condition_for_trainer(trainer_id),
            "dataset": dataset,
            "regime": "real_only" if is_supervised else "L5a_synthetic_only",
            "seed": int(seed),
            "git_sha": _git_sha(),
            "env_hash": "0" * 16,  # placeholder; the freeze_env wrapper writes the real one
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "unknown"),
            "os": os.uname().sysname + " " + os.uname().release,
            "datetime_utc_start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "datetime_utc_end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "wallclock_sec": wallclock,
            "llm_call_count": 0,
            "llm_prompt_token_count": 0,
            "llm_completion_token_count": 0,
            "gpu_hours": wallclock / 3600.0,
            "parent_run_ids": [],
            "config_sha": config_sha,
            "prompt_sha": None,
            "tolerance_window": None,
        }
        write_manifest(run_dir / "manifest.json", manifest)

        append_row(
            _REGISTRY_PATH,
            {
                "run_id": run_id,
                "phase": 1,
                "condition": _condition_for_trainer(trainer_id),
                "dataset": dataset,
                "regime": "real_only" if is_supervised else "L5a_synthetic_only",
                "seed": int(seed),
                "config_sha": config_sha,
                "git_sha": _git_sha(),
                "env_hash": "0" * 16,
                "datetime_utc_start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "wallclock_sec": wallclock,
                "gpu_hours": wallclock / 3600.0,
                "mrr": metrics.get("mrr", ""),
                "ndcg5": metrics.get("ndcg5", ""),
                "ndcg10": metrics.get("ndcg10", ""),
                "latency_ms_per_rec": metrics.get("latency_ms_per_rec", ""),
                "gate_status": "n/a" if is_supervised else "pending",
                "parent_run_ids": [],
                "notes": "smoke" if smoke else "",
            },
        )

    # ---- tolerance freeze (supervised real-only only) --------------------
    if is_supervised and not smoke and len(per_seed_metrics) >= 2:
        tolerances = derive_from_per_seed_metrics(per_seed_metrics)
        try:
            freeze_in_endpoints_lock(
                endpoints_lock_path=_ENDPOINTS_LOCK,
                dataset=dataset,
                tolerances=tolerances,
                frozen_at_run_id=planned_runs[-1]["run_id"],
            )
            click.echo(f"[paus train] tolerance frozen for {dataset}: {tolerances}")
        except ToleranceFrozenError as e:
            if allow_tolerance_overwrite:
                click.echo(f"WARNING: skipping freeze (already frozen): {e}", err=True)
            else:  # pragma: no cover — guarded above
                raise click.ClickException(str(e)) from e
    elif is_supervised and smoke:
        click.echo("[paus train] smoke run — tolerance freeze skipped on purpose.")
    elif is_supervised:
        click.echo(
            "[paus train] fewer than 2 seeds — tolerance freeze skipped (need ≥2 for σ).",
            err=True,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_seeds(s: str) -> list[int]:
    out: list[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(int(tok))
    return out


def _condition_for_trainer(trainer_id: str) -> str:
    return {
        "nrms_supervised_real": "real-only-supervised",
        "nrms_kl_from_laus": "LAUS-KL",
    }.get(trainer_id, "unknown-trainer")


def _make_run_id(*, phase: int, dataset: str, condition: str, seed: int, config_sha8: str) -> str:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"phase{phase}-{dataset}-{condition}-{seed}-{now}-{config_sha8}"


def _git_sha() -> str:
    """Return the current git SHA, or a placeholder if we can't read it."""
    try:
        import subprocess

        out = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()[:40]
    except Exception:  # pragma: no cover
        return "0" * 7


# Silence unused-imports for helpers needed lazily by the manifest writer.
_ = (read_json, write_json)
