"""``paus ingest`` — dataset parquet conversion."""

from __future__ import annotations

from pathlib import Path

import click

from ..common.config import load_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATHS = {
    "mind": _REPO_ROOT / "configs" / "datasets" / "mind.yaml",
    "adressa": _REPO_ROOT / "configs" / "datasets" / "adressa.yaml",
    "ebnerd": _REPO_ROOT / "configs" / "datasets" / "ebnerd.yaml",
}


@click.command()
@click.option(
    "--dataset",
    type=click.Choice(["mind", "adressa", "ebnerd"]),
    required=True,
)
def cmd(dataset: str) -> None:
    """Ingest a dataset (raw -> parquet, SHA-256, row-count checks)."""
    cfg_path = _CONFIG_PATHS[dataset]
    cfg = load_config(cfg_path)

    if dataset == "mind":
        from ..data import mind_ingest

        result = mind_ingest.ingest(cfg)
    elif dataset == "adressa":
        from ..data import adressa_ingest

        result = adressa_ingest.ingest(cfg)
    elif dataset == "ebnerd":
        from ..data import ebnerd_ingest

        result = ebnerd_ingest.ingest(cfg)
    else:  # unreachable; click enforces choices
        raise click.UsageError(f"Unknown dataset: {dataset!r}")

    click.echo(f"[paus ingest] {dataset} -> row counts: {result.get('row_counts', {})}")
    if "row_count_check_vs_park2025_table1" in result:
        click.echo(
            f"[paus ingest] {dataset} row-count check vs Park 2025 Table 1: "
            f"{result['row_count_check_vs_park2025_table1']}"
        )
