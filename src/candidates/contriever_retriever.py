"""Contriever-based candidate retrieval.

Per Park 2025 §3 Candidate Sampling + ``docs/implementation_assumptions.md``
A17, A19, A20, A21, A22, A23:
- Embed each article in the user's current history with Contriever (title-only, A18).
- Mean-pool the per-article embeddings into a single user-history embedding (A19).
- Retrieve the top-L article ids from the FAISS index by cosine similarity (A20),
  breaking ties by article id ascending (A21), excluding articles already in
  the user's history (A23), at every simulation step (A22).

Status: SKELETON. TODO before running MIND simulator:
- TODO[contriever_retriever-1] wire the loaded FAISS index from `contriever_index.load_index`
- TODO[contriever_retriever-2] mean-pool aggregation of per-article embeddings
- TODO[contriever_retriever-3] retrieve top-(L + |H|) then filter history overlap
  to guarantee L survivors
- TODO[contriever_retriever-4] deterministic tie-breaking sort by article id
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def retrieve(
    *,
    user_history: Iterable[str],
    L: int,
    index: Any,
    article_text: dict[str, str],
    cold_start_fallback: Any = None,
) -> list[str]:
    """Return L article ids most similar to the mean-pooled user history embedding."""
    raise NotImplementedError(
        "TODO[contriever_retriever-1..4]: implement Contriever retrieval. Phase-1 step 6."
    )
