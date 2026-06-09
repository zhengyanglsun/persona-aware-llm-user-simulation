"""``paus persona-simulate`` — PHASE-2 RESERVED."""

from __future__ import annotations

import sys

import click


@click.command()
def cmd() -> None:
    click.echo(
        "Phase 2 — persona simulator is disabled until the Phase-1 MIND reproduction "
        "gate passes.",
        err=True,
    )
    sys.exit(1)
