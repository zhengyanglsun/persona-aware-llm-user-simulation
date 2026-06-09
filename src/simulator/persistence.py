"""Per-run simulator output persistence.

Writes:
- outputs/simulator/click_sequences.parquet
- outputs/simulator/candidates.parquet
- outputs/simulator/probabilities.parquet
- outputs/simulator/per_step_log.jsonl.gz
- outputs/simulator/prompts_sample.jsonl.gz (full + redacted variant)

Status: SKELETON.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_outputs(*, run_dir: Path, payload: dict[str, Any]) -> None:
    """Write the full per-run simulator output bundle.

    Status: SKELETON. Phase-1 step 10.
    """
    raise NotImplementedError("TODO[simulator_persistence-1]: implement per-run simulator persistence.")
