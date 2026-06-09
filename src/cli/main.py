"""``paus`` CLI dispatcher (Click-based).

Subcommands:
- ``ingest`` — dataset parquet conversion
- ``verify-pool`` — article-separation check
- ``freeze-plan`` — SHA-256 of ``docs/statistical_plan.md`` -> ``docs/endpoints_lock.json``
- ``simulate`` — LAUS simulator (Phase 1 LAUS rows)
- ``train`` — NRMS-DistilBERT trainer (KL or supervised, per config)
- ``eval`` — recompute metrics for a stored run
- ``gate`` — reproduction-gate evaluator
- ``report`` — per-dataset markdown report
- ``reproduce`` — byte-level re-run of a stored run
- ``persona-infer`` / ``persona-simulate`` / ``persona-sweep`` — PHASE-2 stubs
"""

from __future__ import annotations

import click

from . import (
    eval_nrms,
    freeze_plan,
    gate_check,
    ingest,
    persona_infer,
    persona_simulate,
    persona_sweep,
    reproduce,
    report,
    simulate,
    train_nrms,
    verify_pool,
)


@click.group(name="paus")
@click.version_option()
def cli() -> None:
    """Phase-1 paper-based independent reproduction of Park 2025 LAUS."""


cli.add_command(ingest.cmd, name="ingest")
cli.add_command(verify_pool.cmd, name="verify-pool")
cli.add_command(freeze_plan.cmd, name="freeze-plan")
cli.add_command(simulate.cmd, name="simulate")
cli.add_command(train_nrms.cmd, name="train")
cli.add_command(eval_nrms.cmd, name="eval")
cli.add_command(gate_check.cmd, name="gate")
cli.add_command(report.cmd, name="report")
cli.add_command(reproduce.cmd, name="reproduce")
cli.add_command(persona_infer.cmd, name="persona-infer")
cli.add_command(persona_simulate.cmd, name="persona-simulate")
cli.add_command(persona_sweep.cmd, name="persona-sweep")


def main() -> None:  # console_scripts entry point
    cli()


if __name__ == "__main__":
    main()
