"""T=3 distinct random permutation generator (assumption A25 / A26).

Same L candidates across the T permutations; only the candidate -> letter
assignment differs. Determined by a SHA-256-derived per-step seed so paired
conditions reproduce byte-identical orderings.
"""

from __future__ import annotations

import numpy as np

from ..common.seeds import per_step_seed


def make_permutations(
    *,
    L: int,
    T: int,
    user_id: str,
    step_idx: int,
    seed_base: int,
    max_attempts: int = 100,
) -> list[list[int]]:
    """Return T distinct length-L permutations of ``range(L)``.

    Distinctness is enforced by rejection sampling (cheap for small L, T).
    Deterministic given ``(seed_base, user_id, step_idx)``.

    Raises
    ------
    RuntimeError
        If ``max_attempts`` cannot produce ``T`` distinct permutations.
    """
    if L <= 0 or T <= 0:
        raise ValueError(f"L and T must be positive; got L={L}, T={T}")
    if T == 1:
        # Special case: T=1 ablation. Deterministic identity-or-rotation here
        # would mask a class of bugs, so we still sample with the RNG.
        rng = np.random.default_rng(per_step_seed(seed_base, user_id, step_idx))
        return [rng.permutation(L).tolist()]

    seed = per_step_seed(seed_base, user_id, step_idx)
    rng = np.random.default_rng(seed)
    seen: set[tuple[int, ...]] = set()
    out: list[list[int]] = []
    attempts = 0
    while len(out) < T and attempts < max_attempts:
        attempts += 1
        perm = rng.permutation(L).tolist()
        key = tuple(perm)
        if key in seen:
            continue
        seen.add(key)
        out.append(perm)
    if len(out) < T:
        raise RuntimeError(
            f"Could not sample {T} distinct length-{L} permutations within {max_attempts} attempts."
        )
    return out


def average_probabilities(
    *,
    per_permutation_letter_probs: list[list[float]],
    permutations: list[list[int]],
    L: int,
) -> list[float]:
    """Average per-permutation letter probabilities back into candidate-id space.

    Park 2025 §3 averaging (paper-explicit, assumption A27): for each
    permutation ``t``, the letter at position ``p`` corresponds to candidate
    ``permutations[t][p]``. The final per-candidate probability is the
    arithmetic mean across permutations.
    """
    if len(per_permutation_letter_probs) != len(permutations):
        raise ValueError(
            "per_permutation_letter_probs and permutations must have the same length T"
        )
    T = len(permutations)
    if T == 0:
        raise ValueError("T must be >= 1")
    totals = [0.0] * L
    for t in range(T):
        perm = permutations[t]
        letter_probs = per_permutation_letter_probs[t]
        if len(perm) != L or len(letter_probs) != L:
            raise ValueError(f"Permutation {t} or letter probs has wrong length")
        for letter_pos, candidate_idx in enumerate(perm):
            totals[candidate_idx] += letter_probs[letter_pos]
    return [x / T for x in totals]
