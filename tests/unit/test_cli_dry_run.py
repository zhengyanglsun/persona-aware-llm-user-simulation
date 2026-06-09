"""Tests for ``paus`` CLI dry-run paths (no training, no GPU)."""

from __future__ import annotations

from pathlib import Path

import pytest

click = pytest.importorskip("click")
yaml = pytest.importorskip("yaml")

from click.testing import CliRunner  # noqa: E402

from src.cli.main import cli  # noqa: E402
from src.common.io import read_json, write_json  # noqa: E402


def test_cli_help_lists_phase1_subcommands() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    for sub in ("ingest", "verify-pool", "freeze-plan", "train", "gate", "report"):
        assert sub in result.output


def test_paus_persona_subcommands_refuse_in_phase_1() -> None:
    runner = CliRunner()
    for sub in ("persona-infer", "persona-simulate", "persona-sweep"):
        result = runner.invoke(cli, [sub])
        assert result.exit_code != 0, f"{sub} should refuse in Phase 1"
        assert "Phase 2" in result.output or "Phase 2" in (result.stderr or "")


def test_freeze_plan_command_records_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The freeze-plan CLI hashes docs/statistical_plan.md and records the SHA."""
    # Patch the constants the freeze_plan module reads at import time.
    from src.cli import freeze_plan as fp

    plan = tmp_path / "statistical_plan.md"
    plan.write_text("# v1\n", encoding="utf-8")
    lock = tmp_path / "endpoints_lock.json"
    write_json(lock, {"frozen": False, "statistical_plan_sha": None})

    monkeypatch.setattr(fp, "_PLAN_PATH", plan)
    monkeypatch.setattr(fp, "_LOCK_PATH", lock)

    runner = CliRunner()
    result = runner.invoke(fp.cmd, [])
    assert result.exit_code == 0, result.output
    assert "statistical_plan_sha" in result.output
    assert read_json(lock)["statistical_plan_sha"] is not None


def test_train_dry_run_refuses_without_recorded_plan_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-flight gate G-A: if statistical_plan_sha is null, train must refuse."""
    from src.cli import train_nrms

    # Build a minimal endpoints_lock with no SHA.
    lock = tmp_path / "endpoints_lock.json"
    write_json(lock, {"frozen": False, "statistical_plan_sha": None})
    plan = tmp_path / "statistical_plan.md"
    plan.write_text("# v1\n", encoding="utf-8")

    monkeypatch.setattr(train_nrms, "_ENDPOINTS_LOCK", lock)
    monkeypatch.setattr(train_nrms, "_STATISTICAL_PLAN", plan)

    # Build a minimal trainer config and dataset config for the CLI to load.
    trainer_cfg = tmp_path / "trainer.yaml"
    trainer_cfg.write_text("trainer_id: nrms_supervised_real\n", encoding="utf-8")
    ds_cfg = tmp_path / "mind.yaml"
    ds_cfg.write_text(
        "paths:\n  pool_separation_report: data/processed/mind/pool_separation_report.json\n"
        "language: en\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(train_nrms._DATASET_CONFIG_PATHS, "mind", ds_cfg)

    runner = CliRunner()
    result = runner.invoke(
        train_nrms.cmd,
        ["--config", str(trainer_cfg), "--dataset", "mind", "--seeds", "0,1", "--dry-run"],
    )
    assert result.exit_code != 0
    assert "statistical_plan_sha" in (result.output + (result.stderr or ""))


def test_train_dry_run_refuses_without_pool_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-flight gate G-D: if pool_separation_report is missing, train must refuse."""
    from src.cli import train_nrms

    # Plan SHA recorded.
    plan = tmp_path / "statistical_plan.md"
    plan.write_text("# v1\n", encoding="utf-8")
    lock = tmp_path / "endpoints_lock.json"
    from src.analysis.plan_sha import record_plan_sha

    write_json(lock, {"frozen": False, "statistical_plan_sha": None})
    record_plan_sha(endpoints_lock_path=lock, plan_path=plan)

    monkeypatch.setattr(train_nrms, "_ENDPOINTS_LOCK", lock)
    monkeypatch.setattr(train_nrms, "_STATISTICAL_PLAN", plan)

    trainer_cfg = tmp_path / "trainer.yaml"
    trainer_cfg.write_text("trainer_id: nrms_supervised_real\n", encoding="utf-8")
    ds_cfg = tmp_path / "mind.yaml"
    # Point to a non-existent pool-separation report.
    ds_cfg.write_text(
        f"paths:\n  pool_separation_report: {tmp_path / 'missing.json'}\n"
        "language: en\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(train_nrms._DATASET_CONFIG_PATHS, "mind", ds_cfg)

    runner = CliRunner()
    result = runner.invoke(
        train_nrms.cmd,
        ["--config", str(trainer_cfg), "--dataset", "mind", "--seeds", "0,1", "--dry-run"],
    )
    assert result.exit_code != 0
    assert "Pool-separation report missing" in (result.output + (result.stderr or ""))


def test_train_dry_run_succeeds_when_all_guards_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All guards pass + --dry-run: command exits 0 without launching training."""
    from src.cli import train_nrms

    plan = tmp_path / "statistical_plan.md"
    plan.write_text("# v1\n", encoding="utf-8")
    lock = tmp_path / "endpoints_lock.json"
    from src.analysis.plan_sha import record_plan_sha
    from src.data.pool_separation import write_pool_separation_report

    write_json(lock, {"frozen": False, "statistical_plan_sha": None})
    record_plan_sha(endpoints_lock_path=lock, plan_path=plan)

    pool_report = tmp_path / "pool_report.json"
    write_pool_separation_report(
        pool_report,
        dataset="mind",
        simulation_pool_size=1,
        evaluation_set_size=1,
        overlap_size=0,
    )

    monkeypatch.setattr(train_nrms, "_ENDPOINTS_LOCK", lock)
    monkeypatch.setattr(train_nrms, "_STATISTICAL_PLAN", plan)
    monkeypatch.setattr(train_nrms, "_ARTIFACTS_ROOT", tmp_path / "artifacts")

    trainer_cfg = tmp_path / "trainer.yaml"
    trainer_cfg.write_text("trainer_id: nrms_supervised_real\n", encoding="utf-8")
    ds_cfg = tmp_path / "mind.yaml"
    ds_cfg.write_text(
        f"paths:\n  pool_separation_report: {pool_report}\nlanguage: en\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(train_nrms._DATASET_CONFIG_PATHS, "mind", ds_cfg)

    runner = CliRunner()
    result = runner.invoke(
        train_nrms.cmd,
        ["--config", str(trainer_cfg), "--dataset", "mind", "--seeds", "0,1", "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output
