"""Search and analytics commands, backed by the API."""

from __future__ import annotations

from typing import Any

import typer

from lankatax_ai.cli.client import logged_in_client
from lankatax_ai.cli.formatting import print_search_results, print_stats

_MODES = {"hybrid", "vector", "keyword"}


def search(
    ctx: typer.Context,
    query: str | None = typer.Argument(None, help="Search query text"),
    mode: str = typer.Option("hybrid", "--mode", "-m", help="hybrid, vector, keyword"),
    category: str | None = typer.Option(None, "--category", "-c", help="Filter by category"),
    doc_type: str | None = typer.Option(None, "--doc-type", "-d", help="Filter by document type"),
    after: str | None = typer.Option(None, "--after", help="Scraped after YYYY-MM-DD"),
    before: str | None = typer.Option(None, "--before", help="Scraped before YYYY-MM-DD"),
    rerank: bool = typer.Option(False, "--rerank", "-r", help="Enable LLM reranking"),
    context: bool = typer.Option(False, "--context", help="Show assembled context"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass semantic cache"),
    multi_query: bool = typer.Option(False, "--multi-query", help="Expand query via LLM"),
    stats: bool = typer.Option(False, "--stats", help="Show search analytics"),
) -> None:
    """Search the tax knowledge base through the API."""
    client = logged_in_client()

    if stats:
        print_stats(client.request("GET", "/api/v1/stats", auth=True))
        return

    if not query:
        typer.echo("Query is required unless using --stats.")
        raise typer.Exit(1)

    if mode not in _MODES:
        typer.echo(f"Invalid mode {mode!r}; use hybrid, vector or keyword.")
        raise typer.Exit(1)

    options = ctx.obj
    payload: dict[str, Any] = {
        "query": query,
        "mode": mode,
        "top_k": options.top_k,
        "rerank": rerank,
        "multi_query": multi_query,
        "use_cache": not no_cache,
        "include_context": context,
        "vector_weight": options.vector_weight,
        "rerank_threshold": options.rerank_threshold,
        "dedup_threshold": options.dedup_threshold,
        "token_budget": options.token_budget,
        "llm_provider": options.llm_provider,
        "category": category,
        "doc_type": doc_type,
        "after": after,
        "before": before,
    }
    print_search_results(client.request("POST", "/api/v1/search", auth=True, json_body=payload))
