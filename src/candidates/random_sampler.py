"""Uniform random candidate sampler.

Returns L=20 unique article ids per (user, step), none of which appear in the
user's current history. Determined by a SHA-256-derived per-step RNG (assumption
A16) so paired conditions at the same seed see identical pools.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from ..common.seeds import per_step_seed


def sample(
    *,
    pool_article_ids: Sequence[str],
    user_history: Iterable[str],
    L: int,
    user_id: str,
    step_idx: int,
    seed_base: int,
) -> list[str]:
    """Return L unique article ids drawn uniformly from ``pool_article_ids``.

    Articles already in ``user_history`` (assumption A23) are excluded.
    Deterministic given (``user_id``, ``step_idx``, ``seed_base``).
    """
    if L <= 0:
        raise ValueError(f"L must be positive, got {L}")
    history_set = set(user_history)
    candidates = [a for a in pool_article_ids if a not in history_set]
    if len(candidates) < L:
        raise ValueError(
            f"Pool has only {len(candidates)} eligible articles after history exclusion; "
            f"cannot sample L={L}."
        )

    seed = per_step_seed(seed_base, user_id, step_idx)
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(candidates), size=L, replace=False)
    chosen_idx.sort()  # stable order before returning is irrelevant to LAUS but useful for tests
    return [candidates[int(i)] for i in chosen_idx]
