"""``paus freeze-plan`` — record SHA-256 of ``docs/statistical_plan.md`` into endpoints_lock.json."""

from __future__ import annotations

from pathlib import Path

import click

from ..analysis.plan_sha import PlanShaFrozenError, record_plan_sha

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PLAN_PATH = _REPO_ROOT / "docs" / "statistical_plan.md"
_LOCK_PATH = _REPO_ROOT / "docs" / "endpoints_lock.json"


@click.command()
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Overwrite an already-recorded SHA. Caller MUST log the change in docs/deviations.md.",
)
def cmd(force: bool) -> None:
    """Pin the SHA-256 of docs/statistical_plan.md as the pre-registration anchor."""
    try:
        sha = record_plan_sha(
            endpoints_lock_path=_LOCK_PATH,
            plan_path=_PLAN_PATH,
            force=force,
        )
    except PlanShaFrozenError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"statistical_plan_sha = {sha}")
