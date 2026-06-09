"""Compare reproduced metrics to Park 2025 Table 2 within the frozen tolerance.

Used by ``paus gate --dataset <name>`` to write
``artifacts/_gates/<dataset>_gate.json``.

Status: SKELETON. TODO before Phase-1 step 16:
- TODO[compare_to_park-1] aggregate per-seed metrics for a given (condition, dataset, regime) by averaging
- TODO[compare_to_park-2] compute pass/fail per metric per row vs Park targets in endpoints_lock.json
- TODO[compare_to_park-3] direction-of-effect check across {LAUS+Supervised > LAUS > LAUS-RCS ≈ LAUS-T1}
- TODO[compare_to_park-4] write the structured gate_report.json
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def evaluate_gate(*, dataset: str, registry_path: Path, endpoints_lock_path: Path, out_path: Path) -> dict[str, Any]:
    """Run the Phase-1 reproduction gate evaluation for *dataset*."""
    raise NotImplementedError(
        "TODO[compare_to_park-1..4]: implement gate evaluator. Phase-1 step 16."
    )
