"""``paus verify-pool`` — assert simulation_pool ∩ eval_articles = ∅."""

from __future__ import annotations

from pathlib import Path

import click

from ..common.config import load_config
from ..data.pool_separation import (
    LeakageError,
    check_disjoint,
    collect_mind_eval_article_ids,
    collect_mind_news_pool_ids,
    write_pool_separation_report,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATHS = {
    "mind": _REPO_ROOT / "configs" / "datasets" / "mind.yaml",
    "adressa": _REPO_ROOT / "configs" / "datasets" / "adressa.yaml",
    "ebnerd": _REPO_ROOT / "configs" / "datasets" / "ebnerd.yaml",
}


@click.command()
@click.option(
    "--dataset",
    type=click.Choice(["mind", "adressa", "ebnerd"]),
    required=True,
)
def cmd(dataset: str) -> None:
    """Run the article-separation check (assumption A62) and write the report."""
    if dataset != "mind":
        raise click.ClickException(
            f"verify-pool for {dataset} is not yet implemented; ingest path is "
            "still a skeleton. Phase-1 step 4 covers MIND only."
        )

    cfg = load_config(_CONFIG_PATHS[dataset])
    news_pq = Path(cfg["paths"]["news_parquet"])
    dev_pq = Path(cfg["paths"]["behaviors_train_parquet"]).with_name("behaviors_dev.parquet")
    report_path = Path(cfg["paths"]["pool_separation_report"])

    if not news_pq.exists():
        raise click.ClickException(
            f"{news_pq} not found. Run `paus ingest --dataset mind` first."
        )
    if not dev_pq.exists():
        raise click.ClickException(
            f"{dev_pq} not found. Run `paus ingest --dataset mind` first."
        )

    pool = collect_mind_news_pool_ids(news_pq)
    eval_ids = collect_mind_eval_article_ids(dev_pq)
    overlap = check_disjoint(pool, eval_ids)

    write_pool_separation_report(
        report_path,
        dataset=dataset,
        simulation_pool_size=len(pool),
        evaluation_set_size=len(eval_ids),
        overlap_size=len(overlap),
        metadata={
            "news_parquet": str(news_pq),
            "behaviors_dev_parquet": str(dev_pq),
        },
    )

    if overlap:
        sample = sorted(overlap)[:10]
        raise click.ClickException(
            f"Leakage detected: overlap_size={len(overlap)}. "
            f"First overlap ids: {sample}. Report written to {report_path}."
        ) from LeakageError("article-separation failed")

    click.echo(
        f"[{dataset}] pool separation OK. "
        f"pool={len(pool)} eval={len(eval_ids)} overlap=0. report={report_path}"
    )
