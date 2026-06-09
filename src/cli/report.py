"""``paus report`` — per-dataset markdown report writer."""

from __future__ import annotations

import click


@click.command()
@click.option("--dataset", required=True, type=click.Choice(["mind", "adressa", "ebnerd"]))
def cmd(dataset: str) -> None:
    """Write ``artifacts/_analysis/<dataset>_report.md``."""
    raise click.ClickException(
        "TODO[report]: wire src.analysis.reports.write_dataset_report. "
        "Phase-1 step 21."
    )
