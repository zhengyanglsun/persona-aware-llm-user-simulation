"""``paus simulate`` — LAUS simulator entrypoint."""

from __future__ import annotations

import click


@click.command()
@click.option("--config", required=True, type=click.Path(exists=True))
@click.option("--dataset", required=True, type=click.Choice(["mind", "adressa", "ebnerd"]))
@click.option("--seeds", default="0", help="Comma-separated seed list, e.g. '0,1,2,3,4'")
def cmd(config: str, dataset: str, seeds: str) -> None:
    """Run the LAUS simulator for one config across one or more seeds."""
    raise click.ClickException(
        "TODO[simulate]: wire src.simulator.loop.run with config-deep-merge "
        "and per-seed dispatch. Phase-1 step 10 / 14."
    )
