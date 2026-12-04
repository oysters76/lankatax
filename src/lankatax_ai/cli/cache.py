"""Semantic cache administration through the API."""

from __future__ import annotations

import typer
from rich import print as rprint

from lankatax_ai.cli.client import logged_in_client
from lankatax_ai.cli.formatting import print_cache_stats


def cache(
    stats: bool = typer.Option(False, "--stats", help="Show cache statistics"),
    clear: bool = typer.Option(False, "--clear", help="Flush all cached results"),
) -> None:
    """Manage the semantic query cache."""
    client = logged_in_client()
    if stats:
        print_cache_stats(client.request("GET", "/api/v1/cache", auth=True))
    elif clear:
        body = client.request("DELETE", "/api/v1/cache", auth=True)
        rprint(f"[green]Cleared {body.get('deleted', 0)} cached entries.[/green]")
    else:
        rprint("[dim]Use --stats or --clear.[/dim]")
