"""KL-divergence trainer for NRMS-DistilBERT (Park 2025 §3.2).

Loss = KL(P_target || P_predicted) per assumption A48. Numerical floor
epsilon = 1e-12 per A49. See sanity tests T-13..T-17 in
``tests/unit/test_kl_loss.py``.

Status: SKELETON. TODO before MIND simulator-trained run:
- TODO[kl_trainer-1] dataset wrapper reading simulator output (parquet)
- TODO[kl_trainer-2] KL forward + epsilon floor; validate via T-15/T-16
- TODO[kl_trainer-3] training loop with batch 64, lr 5e-5, AdamW, warmup 10%
- TODO[kl_trainer-4] early stopping after 3 epochs without val-loss improvement
- TODO[kl_trainer-5] per-epoch JSONL log via src.common.logging_jsonl.JsonlWriter
"""

from __future__ import annotations

import math
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def kl_loss(
    p_target: Any,
    p_predicted: Any,
    epsilon: float = 1e-12,
) -> Any:
    """KL(P_target || P_predicted) with numerical floor on predictions (A49).

    Numerically minimal reference implementation; the trainer uses an
    equivalent vectorized form on torch tensors.
    """
    if torch is None:
        raise ImportError("torch is required for kl_loss")
    if not isinstance(p_target, torch.Tensor):
        p_target = torch.as_tensor(p_target, dtype=torch.float64)
    if not isinstance(p_predicted, torch.Tensor):
        p_predicted = torch.as_tensor(p_predicted, dtype=torch.float64)
    p_predicted = p_predicted.clamp_min(epsilon)
    # Use the convention 0 * log(0/q) = 0.
    log_ratio = torch.where(
        p_target > 0,
        torch.log(p_target / p_predicted),
        torch.zeros_like(p_target),
    )
    return (p_target * log_ratio).sum(dim=-1).mean()


def train(config: dict[str, Any]) -> dict[str, Any]:
    """Train NRMS-DistilBERT with the KL objective. Returns a result summary."""
    raise NotImplementedError(
        "TODO[kl_trainer-1..5]: implement KL trainer. Phase-1 step 13."
    )


def _validate_kl_finite(loss_value: float) -> None:
    """Defensive numerical sanity check."""
    if not math.isfinite(loss_value):
        raise FloatingPointError(f"KL loss is non-finite: {loss_value}")
