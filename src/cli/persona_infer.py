"""``paus persona-infer`` — PHASE-2 RESERVED."""

from __future__ import annotations

import sys

import click


@click.command()
def cmd() -> None:
    click.echo(
        "Phase 2 — persona inference is disabled until the Phase-1 MIND reproduction "
        "gate passes (see docs/protocol_checklist.md §6).",
        err=True,
    )
    sys.exit(1)
