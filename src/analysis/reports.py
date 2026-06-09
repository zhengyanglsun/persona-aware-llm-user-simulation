"""Markdown / CSV report generators for per-dataset Phase-1 summaries.

Status: SKELETON.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_dataset_report(*, dataset: str, registry_path: Path, gate_report_path: Path, out_path: Path) -> Path:
    """Write a markdown summary for one dataset to ``out_path``."""
    raise NotImplementedError(
        "TODO[reports-1]: implement per-dataset markdown report. "
        "Phase-1 step 21 (close-out)."
    )
