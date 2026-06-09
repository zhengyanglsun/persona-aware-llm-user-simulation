"""Tests for the KL-divergence training objective (sanity tests T-13..T-17)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")  # skip the whole file when torch is unavailable

from src.recommender.kl_trainer import kl_loss  # noqa: E402


def test_T13_uniform_target_yields_zero() -> None:
    p = torch.full((20,), 1.0 / 20, dtype=torch.float64)
    out = float(kl_loss(p, p))
    assert math.isclose(out, 0.0, abs_tol=1e-9)


def test_T14_peaked_target_log_K() -> None:
    p_target = torch.zeros(20, dtype=torch.float64)
    p_target[3] = 1.0
    p_pred = torch.full((20,), 1.0 / 20, dtype=torch.float64)
    out = float(kl_loss(p_target, p_pred))
    # KL(one_hot || uniform_K) = log(K)
    assert math.isclose(out, math.log(20), abs_tol=1e-6)


def test_T15_kl_direction_check() -> None:
    p_t = torch.tensor([0.7, 0.2, 0.1], dtype=torch.float64)
    p_p = torch.tensor([0.4, 0.4, 0.2], dtype=torch.float64)
    forward_expected = (
        0.7 * math.log(0.7 / 0.4)
        + 0.2 * math.log(0.2 / 0.4)
        + 0.1 * math.log(0.1 / 0.2)
    )
    assert math.isclose(float(kl_loss(p_t, p_p)), forward_expected, abs_tol=1e-4)


def test_T16_numerical_floor_zero_predicted() -> None:
    p_t = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)
    p_p = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)
    out = float(kl_loss(p_t, p_p))
    assert math.isfinite(out)


def test_T17_kl_gradient_descent_monotone() -> None:
    p_target = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    logits = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    losses: list[float] = []
    lr = 0.5
    for _ in range(50):
        p_pred = torch.softmax(logits, dim=-1)
        loss = kl_loss(p_target, p_pred)
        losses.append(float(loss))
        loss.backward()
        with torch.no_grad():
            logits -= lr * logits.grad  # type: ignore[operator]
            logits.grad = None  # type: ignore[assignment]
    # Allow tiny numerical noise but require an overall monotone decrease.
    for prev, cur in zip(losses[:-1], losses[1:], strict=True):
        assert cur <= prev + 1e-6
    assert losses[-1] < losses[0]
