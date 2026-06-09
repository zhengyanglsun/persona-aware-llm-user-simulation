"""Smoke tests for the supervised NRMS trainer using a tiny fixture model.

These tests use ``src.recommender.nrms_distilbert.random_init_for_smoke_test``
which sidesteps the DistilBERT download and exercises the architecture
plumbing end-to-end on CPU. The tests are skipped when torch is not installed.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.recommender.nrms_distilbert import (  # noqa: E402
    AdditiveAttention,
    UserEncoder,
    random_init_for_smoke_test,
)


def test_additive_attention_output_shape() -> None:
    pool = AdditiveAttention(dim=32, attention_hidden=16)
    x = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5, dtype=torch.bool)
    out = pool(x, mask=mask)
    assert out.shape == (2, 32)


def test_additive_attention_respects_mask() -> None:
    pool = AdditiveAttention(dim=8, attention_hidden=8)
    x = torch.randn(1, 4, 8)
    full_mask = torch.ones(1, 4, dtype=torch.bool)
    masked = torch.tensor([[True, True, False, False]])
    out_full = pool(x, mask=full_mask)
    out_masked = pool(x, mask=masked)
    assert out_full.shape == out_masked.shape == (1, 8)
    # Masking changes the result.
    assert not torch.allclose(out_full, out_masked)


def test_user_encoder_forward() -> None:
    enc = UserEncoder(news_hidden=32, user_hidden=32, n_heads=4, dropout=0.0)
    h = torch.randn(2, 6, 32)
    mask = torch.ones(2, 6, dtype=torch.bool)
    out = enc(h, mask)
    assert out.shape == (2, 32)


def test_smoke_model_forward_and_backward() -> None:
    model = random_init_for_smoke_test(
        vocab_size=100,
        n_tokens=8,
        news_hidden=32,
        user_hidden=32,
        n_heads=4,
    )
    batch, hist_len, n_cand, n_tok = 2, 3, 5, 8
    history_input_ids = torch.randint(0, 100, (batch, hist_len, n_tok))
    history_attention_mask = torch.ones(batch, hist_len, n_tok, dtype=torch.long)
    history_news_mask = torch.ones(batch, hist_len, dtype=torch.bool)
    candidate_input_ids = torch.randint(0, 100, (batch, n_cand, n_tok))
    candidate_attention_mask = torch.ones(batch, n_cand, n_tok, dtype=torch.long)

    logits = model(
        history_input_ids=history_input_ids,
        history_attention_mask=history_attention_mask,
        history_news_mask=history_news_mask,
        candidate_input_ids=candidate_input_ids,
        candidate_attention_mask=candidate_attention_mask,
    )
    assert logits.shape == (batch, n_cand)

    # Cross-entropy with positive at index 0 and a single backward pass.
    target = torch.zeros(batch, dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(logits, target)
    loss.backward()
    # At least one parameter should have a gradient.
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_smoke_model_handles_padded_history() -> None:
    """A history slot fully padded (mask all False, attention_mask all zero) must not crash."""
    model = random_init_for_smoke_test(
        vocab_size=50,
        n_tokens=4,
        news_hidden=16,
        user_hidden=16,
        n_heads=4,
    )
    batch, hist_len, n_cand, n_tok = 1, 4, 3, 4
    history_input_ids = torch.zeros(batch, hist_len, n_tok, dtype=torch.long)
    history_attention_mask = torch.zeros(batch, hist_len, n_tok, dtype=torch.long)
    history_news_mask = torch.tensor([[True, True, False, False]])
    # Make first two slots non-empty.
    history_input_ids[0, 0] = torch.randint(1, 50, (n_tok,))
    history_input_ids[0, 1] = torch.randint(1, 50, (n_tok,))
    history_attention_mask[0, 0] = 1
    history_attention_mask[0, 1] = 1

    candidate_input_ids = torch.randint(0, 50, (batch, n_cand, n_tok))
    candidate_attention_mask = torch.ones(batch, n_cand, n_tok, dtype=torch.long)
    logits = model(
        history_input_ids=history_input_ids,
        history_attention_mask=history_attention_mask,
        history_news_mask=history_news_mask,
        candidate_input_ids=candidate_input_ids,
        candidate_attention_mask=candidate_attention_mask,
    )
    assert torch.isfinite(logits).all()
