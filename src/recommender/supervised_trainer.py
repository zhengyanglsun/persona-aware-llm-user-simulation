"""Supervised NRMS-DistilBERT trainer on real MIND impression-click labels.

Used for the real-only baseline (Phase-1 step 5) and for the L5b real-side of
real+synthetic augmentation. Loss = softmax cross-entropy over an impression's
1 positive + K not-clicked negatives, per the standard NRMS training recipe
(Wu et al. 2019). Park 2025 §4.1 does not specify K; we default to ``K=4``
(assumption A67, documented in ``docs/implementation_assumptions.md``).

Evaluation: per-impression MRR / nDCG@5 / nDCG@10 on MINDsmall-dev
(assumptions A60, A65).

torch + transformers are lazy-imported so the module is safe to import on a
machine without those libraries (e.g. the scaffold-CI host). The actual
``train()`` call requires them.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..common.io import append_jsonl, read_parquet
from ..common.logging_jsonl import JsonlWriter
from ..common.seeds import seed_everything
from .eval import aggregate_mean, ndcg_at_k, reciprocal_rank


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def train(
    *,
    config: dict[str, Any],
    dataset_config: dict[str, Any],
    nrms_config: dict[str, Any],
    seed: int,
    run_dir: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train NRMS-DistilBERT supervised on real click labels.

    Parameters
    ----------
    config : dict
        Trainer config (``configs/trainer/nrms_supervised_real.yaml``).
    dataset_config : dict
        Dataset config (``configs/datasets/mind.yaml``).
    nrms_config : dict
        NRMS architecture config (``configs/models/nrms_distilbert.yaml``).
    seed : int
        RNG seed for this run.
    run_dir : Path
        Per-run artifact directory.
    smoke : bool
        If True, runs a single small batch and exits early. Used by the
        integration smoke test.

    Returns
    -------
    dict
        ``{"metrics": {"mrr","ndcg5","ndcg10","latency_ms_per_rec"},
           "epochs_trained": int, "best_epoch": int, "train_log_path": str}``.
    """
    seed_everything(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    trainer_dir = run_dir / "outputs" / "trainer"
    trainer_dir.mkdir(parents=True, exist_ok=True)
    log_path = trainer_dir / "train_log.jsonl"
    metrics_path = trainer_dir / "metrics.json"

    # torch / transformers are imported here so that this module remains
    # importable on a host without them; the actual training pass requires them.
    try:
        import torch
        from torch.optim import AdamW
        from transformers import AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "torch + transformers are required for supervised_trainer.train. "
            "Run `pip install -e .[gpu]` on the GPU node."
        ) from e

    from .nrms_distilbert import NRMSDistilBERT

    language = dataset_config.get("language", "en")
    model_cfg = dict(nrms_config)
    model_cfg["_language"] = language

    per_lang = nrms_config["news_encoder"]["hf_id_per_language"]
    revisions = nrms_config["news_encoder"].get("hf_revisions") or {}
    tokenizer = AutoTokenizer.from_pretrained(
        per_lang[language], revision=revisions.get(language)
    )

    model = NRMSDistilBERT(model_cfg)

    news_df = read_parquet(Path(dataset_config["paths"]["news_parquet"]))
    behaviors_train = read_parquet(Path(dataset_config["paths"]["behaviors_train_parquet"]))
    behaviors_dev = read_parquet(Path(dataset_config["paths"]["behaviors_dev_parquet"]))

    # Validation split: take ``validation_fraction`` of the training impressions
    # by row order (assumption A51 default 5 %), pinned by seed (A52).
    val_fraction = float(nrms_config["training"].get("validation_fraction", 0.05))
    shuffle_seed = int(nrms_config["training"].get("shuffle_seed", 42))
    behaviors_train_shuffled = behaviors_train.sample(
        frac=1.0, random_state=shuffle_seed
    ).reset_index(drop=True)
    n_val = max(1, int(len(behaviors_train_shuffled) * val_fraction))
    val_split = behaviors_train_shuffled.iloc[:n_val].reset_index(drop=True)
    train_split = behaviors_train_shuffled.iloc[n_val:].reset_index(drop=True)

    title_lookup = dict(zip(news_df["news_id"], news_df["title"].fillna(""), strict=True))
    max_history = int(nrms_config["architecture"].get("user_history_cap", 50))
    max_title_tokens = int(nrms_config["architecture"].get("max_title_length_bpe", 32))
    K_negatives = int(config.get("k_negatives", 4))   # A67 default

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optim_cfg = nrms_config["training"]
    optimizer = AdamW(
        model.parameters(),
        lr=float(optim_cfg["learning_rate"]),
        weight_decay=float(optim_cfg.get("weight_decay", 0.01)),
    )

    batch_size = int(optim_cfg["batch_size"])
    max_epochs = int(config.get("max_epochs", 30))
    patience = int(optim_cfg.get("early_stopping_patience_epochs", 3))
    grad_clip = float(optim_cfg.get("grad_clip_max_norm", 1.0))

    best_val_loss = float("inf")
    best_epoch = -1
    early_stop_counter = 0
    epoch = 0

    with JsonlWriter(log_path) as logger:
        while epoch < max_epochs:
            epoch += 1
            t0 = time.perf_counter()
            train_loss = _run_epoch(
                model=model,
                df=train_split,
                title_lookup=title_lookup,
                tokenizer=tokenizer,
                max_history=max_history,
                max_title_tokens=max_title_tokens,
                K_negatives=K_negatives,
                batch_size=batch_size,
                device=device,
                optimizer=optimizer,
                grad_clip=grad_clip,
                training=True,
                smoke=smoke,
            )
            val_loss = _run_epoch(
                model=model,
                df=val_split,
                title_lookup=title_lookup,
                tokenizer=tokenizer,
                max_history=max_history,
                max_title_tokens=max_title_tokens,
                K_negatives=K_negatives,
                batch_size=batch_size,
                device=device,
                optimizer=None,
                grad_clip=grad_clip,
                training=False,
                smoke=smoke,
            )
            took = time.perf_counter() - t0

            logger.emit(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": float(optim_cfg["learning_rate"]),
                    "time_sec": took,
                    "grad_norm_mean": None,
                    "early_stop_counter": early_stop_counter,
                }
            )

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_epoch = epoch
                early_stop_counter = 0
                _save_best(model, trainer_dir / "best_model.pt")
            else:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    break
            if smoke:
                break

    eval_metrics = _evaluate(
        model=model,
        df=behaviors_dev,
        title_lookup=title_lookup,
        tokenizer=tokenizer,
        max_history=max_history,
        max_title_tokens=max_title_tokens,
        device=device,
        smoke=smoke,
    )
    metrics_path.write_text(json.dumps(eval_metrics, indent=2) + "\n", encoding="utf-8")

    return {
        "metrics": eval_metrics,
        "epochs_trained": epoch,
        "best_epoch": best_epoch,
        "train_log_path": str(log_path),
        "best_model_path": str(trainer_dir / "best_model.pt"),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _iter_supervised_batches(
    df: pd.DataFrame,
    *,
    K_negatives: int,
    rng: np.random.Generator,
    smoke: bool,
) -> Iterator[list[dict[str, Any]]]:
    """Yield per-impression training examples in raw form (not tensors yet).

    Each yielded list is a *batch* (size = ``batch_size`` at the call site).
    Examples without any positive or any negative are skipped.
    """
    batch: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        hist_json = row["history_ids"]
        history = json.loads(hist_json) if isinstance(hist_json, str) else list(hist_json)
        imp_json = row["impressions_pairs"]
        pairs = json.loads(imp_json) if isinstance(imp_json, str) else list(imp_json)
        positives = [nid for nid, lbl in pairs if lbl == 1]
        negatives = [nid for nid, lbl in pairs if lbl == 0]
        if not positives or len(negatives) < 1:
            continue
        for pos in positives:
            n = min(K_negatives, len(negatives))
            neg_idx = rng.choice(len(negatives), size=n, replace=False)
            neg_sample = [negatives[int(i)] for i in neg_idx]
            batch.append(
                {
                    "user_id": row["user_id"],
                    "history": history,
                    "candidates": [pos] + neg_sample,
                    "positive_index": 0,
                }
            )
            if len(batch) >= 1 and smoke and len(batch) >= 2:
                yield batch
                return
        # batch flushing handled at the call site (we just keep appending)
    if batch:
        yield batch


def _run_epoch(
    *,
    model: Any,
    df: pd.DataFrame,
    title_lookup: dict[str, str],
    tokenizer: Any,
    max_history: int,
    max_title_tokens: int,
    K_negatives: int,
    batch_size: int,
    device: Any,
    optimizer: Any | None,
    grad_clip: float,
    training: bool,
    smoke: bool,
) -> float:
    import torch
    import torch.nn.functional as F

    model.train(mode=bool(training))
    rng = np.random.default_rng(0 if not training else None)
    losses: list[float] = []
    pending: list[dict[str, Any]] = []

    for batch in _iter_supervised_batches(df, K_negatives=K_negatives, rng=rng, smoke=smoke):
        pending.extend(batch)
        # Flush in batch_size chunks.
        while len(pending) >= batch_size or (smoke and pending):
            chunk = pending[:batch_size]
            pending = pending[batch_size:]
            tensors = _collate(
                chunk,
                title_lookup=title_lookup,
                tokenizer=tokenizer,
                max_history=max_history,
                max_title_tokens=max_title_tokens,
                device=device,
            )
            logits = model(
                history_input_ids=tensors["history_input_ids"],
                history_attention_mask=tensors["history_attention_mask"],
                history_news_mask=tensors["history_news_mask"],
                candidate_input_ids=tensors["candidate_input_ids"],
                candidate_attention_mask=tensors["candidate_attention_mask"],
            )
            target = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, target)
            if training and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if smoke:
                return sum(losses) / len(losses)
    if not losses:
        return float("nan")
    return sum(losses) / len(losses)


def _collate(
    chunk: list[dict[str, Any]],
    *,
    title_lookup: dict[str, str],
    tokenizer: Any,
    max_history: int,
    max_title_tokens: int,
    device: Any,
) -> dict[str, Any]:
    import torch

    batch = len(chunk)
    hist_len = max_history
    n_cand = max(len(ex["candidates"]) for ex in chunk)
    n_tok = max_title_tokens

    h_ids = torch.zeros(batch, hist_len, n_tok, dtype=torch.long, device=device)
    h_mask = torch.zeros(batch, hist_len, n_tok, dtype=torch.long, device=device)
    h_news_mask = torch.zeros(batch, hist_len, dtype=torch.bool, device=device)
    c_ids = torch.zeros(batch, n_cand, n_tok, dtype=torch.long, device=device)
    c_mask = torch.zeros(batch, n_cand, n_tok, dtype=torch.long, device=device)

    for b, ex in enumerate(chunk):
        history = ex["history"][-hist_len:]  # most-recent hist_len clicks (A43)
        h_titles = [title_lookup.get(nid, "") for nid in history]
        if h_titles:
            enc = tokenizer(
                h_titles,
                padding="max_length",
                truncation=True,
                max_length=n_tok,
                return_tensors="pt",
            )
            n = enc["input_ids"].shape[0]
            h_ids[b, :n] = enc["input_ids"].to(device)
            h_mask[b, :n] = enc["attention_mask"].to(device)
            h_news_mask[b, :n] = True

        c_titles = [title_lookup.get(nid, "") for nid in ex["candidates"]]
        enc_c = tokenizer(
            c_titles,
            padding="max_length",
            truncation=True,
            max_length=n_tok,
            return_tensors="pt",
        )
        n = enc_c["input_ids"].shape[0]
        c_ids[b, :n] = enc_c["input_ids"].to(device)
        c_mask[b, :n] = enc_c["attention_mask"].to(device)

    return {
        "history_input_ids": h_ids,
        "history_attention_mask": h_mask,
        "history_news_mask": h_news_mask,
        "candidate_input_ids": c_ids,
        "candidate_attention_mask": c_mask,
    }


def _evaluate(
    *,
    model: Any,
    df: pd.DataFrame,
    title_lookup: dict[str, str],
    tokenizer: Any,
    max_history: int,
    max_title_tokens: int,
    device: Any,
    smoke: bool,
) -> dict[str, float]:
    """Per-impression MRR / nDCG@5 / nDCG@10 + average latency (ms / impression)."""
    import torch

    model.eval()
    mrrs: list[float] = []
    ndcg5s: list[float] = []
    ndcg10s: list[float] = []
    latencies: list[float] = []

    with torch.no_grad():
        for _, row in df.iterrows():
            hist_json = row["history_ids"]
            history = json.loads(hist_json) if isinstance(hist_json, str) else list(hist_json)
            imp_json = row["impressions_pairs"]
            pairs = json.loads(imp_json) if isinstance(imp_json, str) else list(imp_json)
            if not pairs:
                continue
            ex = {
                "user_id": row["user_id"],
                "history": history,
                "candidates": [nid for nid, _ in pairs],
                "positive_index": -1,  # unused at eval time
            }
            tensors = _collate(
                [ex],
                title_lookup=title_lookup,
                tokenizer=tokenizer,
                max_history=max_history,
                max_title_tokens=max_title_tokens,
                device=device,
            )
            t0 = time.perf_counter()
            logits = model(
                history_input_ids=tensors["history_input_ids"],
                history_attention_mask=tensors["history_attention_mask"],
                history_news_mask=tensors["history_news_mask"],
                candidate_input_ids=tensors["candidate_input_ids"],
                candidate_attention_mask=tensors["candidate_attention_mask"],
            )
            took_ms = (time.perf_counter() - t0) * 1000.0
            scores = logits[0].cpu().tolist()
            relevances = [lbl for _, lbl in pairs]
            mrrs.append(reciprocal_rank(scores, relevances))
            ndcg5s.append(ndcg_at_k(scores, relevances, 5))
            ndcg10s.append(ndcg_at_k(scores, relevances, 10))
            latencies.append(took_ms)
            if smoke and len(mrrs) >= 5:
                break

    return {
        "mrr": aggregate_mean(mrrs),
        "ndcg5": aggregate_mean(ndcg5s),
        "ndcg10": aggregate_mean(ndcg10s),
        "latency_ms_per_rec": aggregate_mean(latencies),
    }


def _save_best(model: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


# Public for tests
__all__ = ["train", "_iter_supervised_batches"]


# Silence "unused" for the optional append_jsonl import — it's intentionally
# exported so tests / future trainers reuse the same writer convention.
_ = append_jsonl
