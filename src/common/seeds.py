"""Single entry point for RNG seeding.

Per-user seeds are derived as ``seed_base + hash(user_id) mod 2**31`` so that
paired conditions at the same ``seed_base`` see the same candidate pools and
permutations (per the paired-comparison guarantee in the statistical plan).
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import Any

_USER_SEED_MODULUS = 1 << 31


def seed_everything(seed: int) -> None:
    """Seed Python ``random``, NumPy, PyTorch (CPU + CUDA if present), and ``PYTHONHASHSEED``.

    Calling this once at the start of a run is sufficient. vLLM workers should
    additionally be passed the same seed via their own config (``vllm`` honours
    a ``seed`` argument on ``LLM`` construction).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    _seed_numpy(seed)
    _seed_torch(seed)


def per_user_seed(seed_base: int, user_id: str) -> int:
    """Return the deterministic per-user RNG seed.

    Uses a stable hash (SHA-256 of the user-id bytes) so the seed does not
    depend on Python's hash randomization.
    """
    h = hashlib.sha256(user_id.encode("utf-8")).digest()
    user_int = int.from_bytes(h[:8], "big", signed=False)
    return (seed_base + user_int) % _USER_SEED_MODULUS


def per_step_seed(seed_base: int, user_id: str, step_idx: int) -> int:
    """Return the deterministic per-(user, step) RNG seed.

    Mixed via SHA-256 over the tuple so that the per-user and per-step
    derivations cannot collide.
    """
    payload = f"{seed_base}|{user_id}|{step_idx}".encode("utf-8")
    h = hashlib.sha256(payload).digest()
    return int.from_bytes(h[:8], "big", signed=False) % _USER_SEED_MODULUS


def _seed_numpy(seed: int) -> None:
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(seed)


def _seed_torch(seed: int) -> Any:
    try:
        import torch
    except ImportError:
        return None
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # type: ignore[no-untyped-call]
        torch.cuda.manual_seed_all(seed)
    # Determinism flags are intentionally NOT set globally here; they belong in
    # per-run config so the user can choose to trade throughput for strict
    # determinism. See `docs/statistical_plan.md`.
    return None
