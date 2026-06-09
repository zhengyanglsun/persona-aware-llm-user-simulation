"""Render the pinned Park 2025 prompt template for a given (history, candidates) pair.

Inputs:
- history article ids in chronological order (oldest first, A32)
- L candidate article ids
- permutation: a list of L indices specifying the order in which candidates
  appear under letters A..T (assumption A26 — same L candidates, different
  letter assignments per permutation)
- article_text: lookup from article_id to title (titles only, A33, A34)

Status: SKELETON. TODO before MIND simulator:
- TODO[renderer-1] truncate titles to 30 whitespace tokens per A33
- TODO[renderer-2] build history_chain string `(News A: <title>) -> ...`
- TODO[renderer-3] build candidate_block with A..T letters mapped through permutation
- TODO[renderer-4] enforce A06 max prompt-token budget at runtime
"""

from __future__ import annotations

from typing import Sequence

from .templates import PARK2025_FIG1_TEMPLATE_V1


def render(
    *,
    history_article_ids: Sequence[str],
    candidate_article_ids: Sequence[str],
    permutation: Sequence[int],
    article_text: dict[str, str],
) -> str:
    """Render the simulator prompt for one (user, step, permutation)."""
    raise NotImplementedError(
        "TODO[renderer-1..4]: implement Park 2025 prompt rendering. Phase-1 step 8."
    )


def _truncate_title(title: str, max_tokens: int = 30) -> str:
    """Truncate ``title`` to at most *max_tokens* whitespace-separated tokens (A33)."""
    tokens = title.split()
    if len(tokens) <= max_tokens:
        return title
    return " ".join(tokens[:max_tokens])


def _ensure_template_is_v1() -> None:
    """Sanity check used by the renderer at import time (debug-only)."""
    _ = PARK2025_FIG1_TEMPLATE_V1  # touch the constant so static analyzers see the dependency
