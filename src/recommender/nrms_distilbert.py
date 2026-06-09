"""NRMS architecture with a DistilBERT news encoder.

Reference: Wu et al. 2019 (NRMS, paper ref [34] in Park 2025); Sanh 2019
(DistilBERT, ref [23]); Park 2025 §3.2.

Architecture (per ``docs/implementation_assumptions.md`` A40-A47):

1. **News encoder.** DistilBERT applied to the title (max 32 BPE tokens, A44).
   The last hidden states of length ``T_tok`` are pooled with an additive
   attention layer to produce a news vector of dim ``news_hidden`` (A41 = 768
   when sharing dimension with DistilBERT; we project to ``user_hidden`` for
   the user encoder).

2. **User encoder.** Per-history news vectors are run through a multi-head
   self-attention block (16 heads, A40) followed by an additive attention to
   produce a user vector of dim ``user_hidden`` (A41 = 256).

3. **Scoring.** Dot product between the user vector and each candidate news
   vector. Returns logits of shape ``(batch, n_candidates)``.

The implementation lazy-imports torch / transformers so the module is safe to
import in environments without those installed (e.g. lint / scaffold checks).
"""

from __future__ import annotations

import math
from typing import Any

try:  # pragma: no cover — exercised only in environments with torch present
    import torch
    from torch import Tensor, nn
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    _HAS_TORCH = False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "torch is required to use src.recommender.nrms_distilbert. "
            "Install via `pip install -e .[gpu]` on the GPU node or `make setup`."
        )


# ---------------------------------------------------------------------------
# Additive attention pooler
# ---------------------------------------------------------------------------


class AdditiveAttention(nn.Module if _HAS_TORCH else object):  # type: ignore[misc]
    """Additive attention pool used by NRMS for both news and user aggregation.

    Given an input sequence of shape ``(batch, seq_len, dim)``, computes a
    learned weighted sum across the sequence dimension, returning
    ``(batch, dim)``. An optional boolean mask of shape ``(batch, seq_len)``
    can be supplied; positions where the mask is ``False`` are excluded.
    """

    def __init__(self, dim: int, attention_hidden: int = 200) -> None:
        _require_torch()
        super().__init__()
        self.query = nn.Linear(dim, attention_hidden, bias=True)
        self.score = nn.Linear(attention_hidden, 1, bias=False)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        # x: (batch, seq_len, dim); mask: (batch, seq_len)
        h = torch.tanh(self.query(x))  # (batch, seq_len, attn_hidden)
        scores = self.score(h).squeeze(-1)  # (batch, seq_len)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # (batch, seq_len)
        weights = torch.nan_to_num(weights, nan=0.0)
        return (x * weights.unsqueeze(-1)).sum(dim=1)  # (batch, dim)


# ---------------------------------------------------------------------------
# News encoder
# ---------------------------------------------------------------------------


class NewsEncoder(nn.Module if _HAS_TORCH else object):  # type: ignore[misc]
    """DistilBERT + dropout + additive attention -> news embedding.

    Parameters
    ----------
    distilbert_hf_id : str
        HuggingFace model id (e.g. ``distilbert-base-uncased``).
    distilbert_revision : str | None
        HF revision SHA (pinned per ``configs/models/nrms_distilbert.yaml``).
    news_hidden : int
        Output news-vector dimension (assumption A41 = 768 when sharing the
        DistilBERT hidden size).
    dropout : float
        Dropout probability (A42 default 0.2).
    freeze_encoder : bool
        Whether to freeze DistilBERT weights (A45 default False).
    """

    def __init__(
        self,
        *,
        distilbert_hf_id: str,
        distilbert_revision: str | None,
        news_hidden: int = 768,
        dropout: float = 0.2,
        freeze_encoder: bool = False,
        attention_hidden: int = 200,
    ) -> None:
        _require_torch()
        super().__init__()
        from transformers import AutoModel  # local import keeps scaffold safe without HF

        self.bert = AutoModel.from_pretrained(distilbert_hf_id, revision=distilbert_revision)
        bert_hidden = int(self.bert.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.attention = AdditiveAttention(bert_hidden, attention_hidden=attention_hidden)
        self.proj: nn.Module
        if bert_hidden == news_hidden:
            self.proj = nn.Identity()
        else:
            self.proj = nn.Linear(bert_hidden, news_hidden, bias=True)

        if freeze_encoder:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        # input_ids: (batch, n_tokens); attention_mask: (batch, n_tokens)
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state  # (batch, n_tokens, bert_hidden)
        h = self.dropout(h)
        mask_bool = attention_mask.bool()
        pooled = self.attention(h, mask=mask_bool)  # (batch, bert_hidden)
        return self.proj(pooled)


# ---------------------------------------------------------------------------
# User encoder
# ---------------------------------------------------------------------------


class UserEncoder(nn.Module if _HAS_TORCH else object):  # type: ignore[misc]
    """Multi-head self-attention + additive attention over user history news vectors."""

    def __init__(
        self,
        *,
        news_hidden: int,
        user_hidden: int = 256,
        n_heads: int = 16,
        dropout: float = 0.2,
        attention_hidden: int = 200,
    ) -> None:
        _require_torch()
        super().__init__()
        # PyTorch MultiheadAttention requires embed_dim % num_heads == 0.
        if news_hidden % n_heads != 0:
            raise ValueError(
                f"news_hidden ({news_hidden}) must be divisible by n_heads ({n_heads})"
            )
        self.mha = nn.MultiheadAttention(
            embed_dim=news_hidden,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.attention = AdditiveAttention(news_hidden, attention_hidden=attention_hidden)
        self.proj = nn.Linear(news_hidden, user_hidden, bias=True) if news_hidden != user_hidden else nn.Identity()

    def forward(self, history_news_vectors: Tensor, history_mask: Tensor) -> Tensor:
        # history_news_vectors: (batch, hist_len, news_hidden)
        # history_mask: (batch, hist_len)  True = real position, False = padding
        key_padding_mask = ~history_mask  # nn.MultiheadAttention expects True = ignore
        attended, _ = self.mha(
            history_news_vectors,
            history_news_vectors,
            history_news_vectors,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        attended = self.dropout(attended)
        pooled = self.attention(attended, mask=history_mask)  # (batch, news_hidden)
        return self.proj(pooled)


# ---------------------------------------------------------------------------
# Full NRMS-DistilBERT model
# ---------------------------------------------------------------------------


class NRMSDistilBERT(nn.Module if _HAS_TORCH else object):  # type: ignore[misc]
    """End-to-end NRMS with a DistilBERT news encoder."""

    def __init__(self, config: dict[str, Any]) -> None:
        _require_torch()
        super().__init__()
        self.config = config

        arch = config.get("architecture", {})
        encoder = config.get("news_encoder", {})
        per_lang = encoder.get("hf_id_per_language", {})
        revisions = encoder.get("hf_revisions", {}) or {}
        language = config.get("_language", "en")
        if language not in per_lang:
            raise KeyError(
                f"news_encoder.hf_id_per_language must include language {language!r}; "
                f"present languages: {list(per_lang)}"
            )

        news_hidden = int(arch.get("news_encoder_hidden", 768))
        user_hidden = int(arch.get("user_encoder_hidden", 256))
        n_heads = int(arch.get("self_attention_heads", 16))
        dropout = float(arch.get("dropout", 0.2))

        self.news_encoder = NewsEncoder(
            distilbert_hf_id=per_lang[language],
            distilbert_revision=revisions.get(language),
            news_hidden=news_hidden,
            dropout=dropout,
            freeze_encoder=bool(encoder.get("freeze", False)),
        )
        self.user_encoder = UserEncoder(
            news_hidden=news_hidden,
            user_hidden=user_hidden,
            n_heads=n_heads,
            dropout=dropout,
        )
        # We score by dot product user . news, so news vectors are projected to user_hidden too.
        self.news_to_user_proj: nn.Module
        if news_hidden == user_hidden:
            self.news_to_user_proj = nn.Identity()
        else:
            self.news_to_user_proj = nn.Linear(news_hidden, user_hidden, bias=False)

    # ---- public API ------------------------------------------------------

    def encode_news(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Encode a flat batch of news titles -> (batch, user_hidden)."""
        news_vec = self.news_encoder(input_ids, attention_mask)
        return self.news_to_user_proj(news_vec)

    def encode_user(self, history_news_vectors: Tensor, history_mask: Tensor) -> Tensor:
        """Aggregate per-user history vectors -> (batch, user_hidden)."""
        return self.user_encoder(history_news_vectors, history_mask)

    def score(self, user_vec: Tensor, candidate_vecs: Tensor) -> Tensor:
        """Per-candidate logits via dot product.

        user_vec: (batch, dim); candidate_vecs: (batch, n_candidates, dim).
        Returns: (batch, n_candidates).
        """
        return torch.einsum("bd,bcd->bc", user_vec, candidate_vecs)

    def forward(
        self,
        *,
        history_input_ids: Tensor,
        history_attention_mask: Tensor,
        history_news_mask: Tensor,
        candidate_input_ids: Tensor,
        candidate_attention_mask: Tensor,
    ) -> Tensor:
        """End-to-end forward.

        history_input_ids:        (batch, hist_len, n_tokens)
        history_attention_mask:   (batch, hist_len, n_tokens)  per-token mask for DistilBERT
        history_news_mask:        (batch, hist_len)            True = real news position
        candidate_input_ids:      (batch, n_candidates, n_tokens)
        candidate_attention_mask: (batch, n_candidates, n_tokens)

        Returns: (batch, n_candidates) logits.
        """
        batch, hist_len, n_tok = history_input_ids.shape
        _, n_cand, _ = candidate_input_ids.shape

        # Encode history news in one flat batch.
        h_flat_ids = history_input_ids.reshape(batch * hist_len, n_tok)
        h_flat_mask = history_attention_mask.reshape(batch * hist_len, n_tok)
        # Avoid feeding all-zero attention masks (purely padded slots) to DistilBERT.
        nonempty = h_flat_mask.sum(dim=-1) > 0
        history_vecs_flat = torch.zeros(
            batch * hist_len,
            int(self.news_encoder.proj.out_features) if isinstance(self.news_encoder.proj, nn.Linear) else int(h_flat_ids.shape[-1]),
            device=h_flat_ids.device,
            dtype=torch.float32,
        )
        if nonempty.any():
            encoded = self.news_encoder(h_flat_ids[nonempty], h_flat_mask[nonempty])
            history_vecs_flat[nonempty] = encoded.to(history_vecs_flat.dtype)
        # Project to user_hidden if needed.
        history_vecs_flat = self.news_to_user_proj(history_vecs_flat)
        user_dim = history_vecs_flat.shape[-1]
        history_vecs = history_vecs_flat.reshape(batch, hist_len, user_dim)

        user_vec = self.user_encoder(history_vecs, history_news_mask)

        # Encode candidates in one flat batch.
        c_flat_ids = candidate_input_ids.reshape(batch * n_cand, n_tok)
        c_flat_mask = candidate_attention_mask.reshape(batch * n_cand, n_tok)
        cand_vecs_flat = self.encode_news(c_flat_ids, c_flat_mask)
        cand_vecs = cand_vecs_flat.reshape(batch, n_cand, user_dim)

        return self.score(user_vec, cand_vecs)


# ---------------------------------------------------------------------------
# Lightweight test helper (used by tests/integration/test_trainer_smoke.py)
# ---------------------------------------------------------------------------


def random_init_for_smoke_test(
    *,
    vocab_size: int = 100,
    n_tokens: int = 8,
    news_hidden: int = 32,
    user_hidden: int = 32,
    n_heads: int = 4,
) -> Any:
    """Return a tiny torch-only NRMS variant for smoke tests.

    This bypasses DistilBERT (which would require downloading model weights)
    and uses a random ``nn.Embedding`` + the rest of the NRMS pipeline so the
    forward / backward path can be exercised on CPU in a unit test.
    """
    _require_torch()

    class _TinyNewsEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, news_hidden)
            self.dropout = nn.Dropout(0.0)
            self.attention = AdditiveAttention(news_hidden, attention_hidden=16)

        def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
            h = self.dropout(self.emb(ids))  # (batch, n_tokens, news_hidden)
            return self.attention(h, mask.bool())

    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.news = _TinyNewsEncoder()
            self.user = UserEncoder(
                news_hidden=news_hidden,
                user_hidden=user_hidden,
                n_heads=n_heads,
                dropout=0.0,
            )
            self.proj = nn.Identity()

        def encode_news(self, ids: Tensor, mask: Tensor) -> Tensor:
            return self.news(ids, mask)

        def forward(
            self,
            *,
            history_input_ids: Tensor,
            history_attention_mask: Tensor,
            history_news_mask: Tensor,
            candidate_input_ids: Tensor,
            candidate_attention_mask: Tensor,
        ) -> Tensor:
            batch, hist_len, n_tok = history_input_ids.shape
            _, n_cand, _ = candidate_input_ids.shape
            h_ids = history_input_ids.reshape(batch * hist_len, n_tok)
            h_mask = history_attention_mask.reshape(batch * hist_len, n_tok)
            # Ensure no all-zero rows so AdditiveAttention is well-defined.
            h_mask = torch.where(h_mask.sum(-1, keepdim=True) > 0, h_mask, torch.ones_like(h_mask))
            h = self.news(h_ids, h_mask).reshape(batch, hist_len, news_hidden)
            user = self.user(h, history_news_mask)
            c_ids = candidate_input_ids.reshape(batch * n_cand, n_tok)
            c_mask = candidate_attention_mask.reshape(batch * n_cand, n_tok)
            c_mask = torch.where(c_mask.sum(-1, keepdim=True) > 0, c_mask, torch.ones_like(c_mask))
            c = self.news(c_ids, c_mask).reshape(batch, n_cand, news_hidden)
            return torch.einsum("bd,bcd->bc", user, c)

    return _Tiny()


__all__ = [
    "AdditiveAttention",
    "NewsEncoder",
    "UserEncoder",
    "NRMSDistilBERT",
    "random_init_for_smoke_test",
]


# Avoid math being flagged unused if torch isn't installed at lint time.
_ = math
