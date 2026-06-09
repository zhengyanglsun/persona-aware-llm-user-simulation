"""``paus reproduce`` — byte-level re-run of a stored run."""

from __future__ import annotations

import click


@click.command()
@click.option("--run-id", required=True)
def cmd(run_id: str) -> None:
    """Re-execute the CLI entrypoint that produced a stored run.

    Asserts current git SHA + env hash match the stored ones, refuses
    otherwise, then re-runs and diffs the regenerated metrics against the
    original (mrr/ndcg5/ndcg10 within 1e-4 absolute, latency within ±10 %).
    """
    raise click.ClickException(
        "TODO[reproduce]: implement byte-level reproducibility command. "
        "Spec in artifact §8.12."
    )
