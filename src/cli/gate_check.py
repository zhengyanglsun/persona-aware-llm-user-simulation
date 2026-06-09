"""``paus gate`` — Phase-1 reproduction-gate evaluator."""

from __future__ import annotations

import click


@click.command()
@click.option("--dataset", required=True, type=click.Choice(["mind", "adressa", "ebnerd"]))
def cmd(dataset: str) -> None:
    """Compare reproduced per-seed metrics to Park 2025 Table 2 within frozen tolerance."""
    raise click.ClickException(
        "TODO[gate]: wire src.analysis.compare_to_park.evaluate_gate. "
        "Phase-1 step 16."
    )
