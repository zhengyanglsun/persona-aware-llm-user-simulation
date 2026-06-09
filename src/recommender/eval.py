"""MRR, nDCG@k, latency evaluators.

Per Park 2025 Table 2 metrics and assumptions A60 (per-impression eval), A64
(latency at batch=1), A65 (no cross-impression batching).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import mean


def reciprocal_rank(scores: Sequence[float], relevances: Sequence[int]) -> float:
    """RR for a single impression. ``relevances[i] = 1`` iff candidate i was clicked.

    Higher score = more likely to be clicked. Empty or all-negative impressions
    return ``float('nan')``.
    """
    if not scores:
        return float("nan")
    if len(scores) != len(relevances):
        raise ValueError("scores and relevances must have the same length")
    if sum(1 for r in relevances if r > 0) == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    for rank, idx in enumerate(order, start=1):
        if relevances[idx] > 0:
            return 1.0 / rank
    return float("nan")  # unreachable given the all-negative guard above


def ndcg_at_k(scores: Sequence[float], relevances: Sequence[int], k: int) -> float:
    """nDCG@k for a single impression.

    Matches ``sklearn.metrics.ndcg_score`` per sanity test T-22 (1e-9 tolerance).
    Empty or all-negative impressions return ``float('nan')``.
    """
    if not scores:
        return float("nan")
    if len(scores) != len(relevances):
        raise ValueError("scores and relevances must have the same length")
    if k <= 0:
        raise ValueError(f"k must be positive; got {k}")
    if sum(1 for r in relevances if r > 0) == 0:
        return float("nan")

    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    dcg = 0.0
    for rank, idx in enumerate(order[:k], start=1):
        rel = relevances[idx]
        if rel > 0:
            dcg += (2 ** rel - 1) / math.log2(rank + 1)

    ideal_rels = sorted(relevances, reverse=True)
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels[:k], start=1):
        if rel > 0:
            idcg += (2 ** rel - 1) / math.log2(rank + 1)
    if idcg <= 0:
        return float("nan")
    return dcg / idcg


def aggregate_mean(per_impression_values: Sequence[float]) -> float:
    """Mean over impressions, skipping NaN (degenerate-impression handling, T-23)."""
    finite = [v for v in per_impression_values if not math.isnan(v)]
    if not finite:
        return float("nan")
    return mean(finite)
