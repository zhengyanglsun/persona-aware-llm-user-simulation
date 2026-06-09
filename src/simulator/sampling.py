"""Next-click sampling from averaged P_i (assumption A28 default temperature 1.0).

Status: minimal reference implementation; loop.py wires this into the simulator.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def sample_next_click(
    *,
    averaged_probabilities: Sequence[float],
    candidate_ids: Sequence[str],
    rng: np.random.Generator,
    temperature: float = 1.0,
) -> str:
    """Sample one candidate id from ``averaged_probabilities``.

    Temperature is applied to the probabilities (rescale + renormalize). The
    default temperature is 1.0 (A28). ``rng`` should be the per-(user, step) RNG
    so paired conditions reproduce byte-identical sample sequences.
    """
    if len(averaged_probabilities) != len(candidate_ids):
        raise ValueError("averaged_probabilities and candidate_ids must have the same length")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0; got {temperature}")
    probs = np.asarray(averaged_probabilities, dtype=np.float64)
    if temperature != 1.0:
        probs = probs ** (1.0 / temperature)
    z = probs.sum()
    if z <= 0:
        raise ValueError("averaged_probabilities sum is non-positive")
    probs = probs / z
    idx = int(rng.choice(len(candidate_ids), p=probs))
    return candidate_ids[idx]
