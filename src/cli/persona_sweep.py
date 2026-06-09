"""``paus persona-sweep`` — PHASE-2 RESERVED."""

from __future__ import annotations

import sys

import click


@click.command()
def cmd() -> None:
    click.echo(
        "Phase 2 — persona condition sweep (C1..C10 + C8a..C8i) is disabled until "
        "the Phase-1 MIND reproduction gate passes.",
        err=True,
    )
    sys.exit(1)
