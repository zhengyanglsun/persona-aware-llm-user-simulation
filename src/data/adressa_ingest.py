"""Adressa ingestion (one-week).

Per `docs/implementation_assumptions.md` A57: Park 2025 references Yi et al.
2024 for preprocessing; we use a defensible default and document the deviation.

Status: SKELETON. TODO before running Adressa baseline:
- TODO[adressa_ingest-1] event-log parser (Adressa records are JSON-per-line)
- TODO[adressa_ingest-2] click definition (read_time > threshold per A57)
- TODO[adressa_ingest-3] chronological split (last 24h test, prior 24h val, rest train)
- TODO[adressa_ingest-4] write parquet; SHA-256
- TODO[adressa_ingest-5] honour A57 read-time threshold from config
"""

from __future__ import annotations

from typing import Any


def ingest(config: dict[str, Any]) -> dict[str, Any]:
    raise NotImplementedError(
        "TODO[adressa_ingest]: implement after MIND. Phase-1 step 19."
    )
