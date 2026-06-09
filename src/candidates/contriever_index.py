"""Build / load a FAISS index of Contriever embeddings over the simulation pool.

Status: SKELETON. TODO before running MIND simulator:
- TODO[contriever_index-1] load Contriever via `transformers.AutoModel.from_pretrained`
  using the pinned revision in ``configs/models/contriever.yaml``
- TODO[contriever_index-2] embed simulation-pool news (title-only per A18)
- TODO[contriever_index-3] build FAISS IndexFlatIP with L2-normalized vectors
  (per ``configs/models/contriever.yaml::index``)
- TODO[contriever_index-4] persist index + article_id ordering to disk so the
  simulator can mmap it on subsequent runs
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_index(
    *,
    pool_article_ids: list[str],
    article_text: dict[str, str],
    config: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Embed the simulation pool with Contriever and write a FAISS index to disk."""
    raise NotImplementedError(
        "TODO[contriever_index-1..4]: build Contriever FAISS index. Phase-1 step 6."
    )


def load_index(index_dir: Path) -> Any:
    """Memory-map a previously-built FAISS index + article_id ordering."""
    raise NotImplementedError(
        "TODO[contriever_index-5]: load persisted FAISS index. Phase-1 step 6."
    )
