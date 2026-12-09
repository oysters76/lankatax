"""LankaTax AI CLI — a thin client over the HTTP API."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import typer

from lankatax_ai.cli.ask import ask
from lankatax_ai.cli.cache import cache
from lankatax_ai.cli.ingest import ingest
from lankatax_ai.cli.login import login
from lankatax_ai.cli.prompts import prompts_app
from lankatax_ai.cli.scrape import scrape
from lankatax_ai.cli.search import search

app = typer.Typer(name="lankatax", help="LankaTax AI - Sri Lanka Tax RAG pipeline")


@dataclass
class GlobalOptions:
    """Search tuning knobs, forwarded into the search request body."""

    llm_provider: str = "gemini"
    token_budget: int | None = None
    rerank_threshold: int = 3
    vector_weight: float = 0.7
    dedup_threshold: float = 0.6
    top_k: int = 5


@app.callback()
def main(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
    llm: str = typer.Option("gemini", "--llm", help="LLM provider for search"),
    token_budget: int | None = typer.Option(None, "--token-budget", help="Context token budget"),
    rerank_threshold: int = typer.Option(3, "--rerank-threshold", help="Min rerank score 1-10"),
    vector_weight: float = typer.Option(0.7, "--vector-weight", help="Hybrid vector weight 0-1"),
    dedup_threshold: float = typer.Option(0.6, "--dedup-threshold", help="Dedup cosine 0-1"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Default results count"),
) -> None:
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    ctx.obj = GlobalOptions(
        llm_provider=llm,
        token_budget=token_budget,
        rerank_threshold=rerank_threshold,
        vector_weight=vector_weight,
        dedup_threshold=dedup_threshold,
        top_k=top_k,
    )


app.command()(login)
app.command()(ask)
app.command()(search)
app.command()(scrape)
app.command()(ingest)
app.command()(cache)
app.add_typer(prompts_app, name="prompts")


if __name__ == "__main__":
    app()
