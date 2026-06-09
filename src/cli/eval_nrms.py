"""``paus eval`` — recompute metrics for a stored run."""

from __future__ import annotations

import click


@click.command()
@click.option("--run-id", required=True)
def cmd(run_id: str) -> None:
    """Recompute MRR/nDCG/latency from a stored run's ``eval_predictions.parquet``."""
    raise click.ClickException(
        "TODO[eval]: reload predictions parquet + recompute metrics via "
        "src.recommender.eval. Phase-1 step 5 / 14."
    )
