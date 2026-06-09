"""EB-NeRD (small) ingestion.

Status: SKELETON. TODO before running EB-NeRD baseline:
- TODO[ebnerd_ingest-1] parser for EB-NeRD-small archive (parquet / JSON depending on release version A58)
- TODO[ebnerd_ingest-2] split definition per A59 (simulation pool = EB-NeRD-small-train news)
- TODO[ebnerd_ingest-3] write parquet; SHA-256
"""

from __future__ import annotations

from typing import Any


def ingest(config: dict[str, Any]) -> dict[str, Any]:
    raise NotImplementedError(
        "TODO[ebnerd_ingest]: implement after Adressa. Phase-1 step 20."
    )
