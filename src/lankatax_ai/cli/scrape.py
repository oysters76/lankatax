"""Scrape command, backed by the API job and status endpoints."""

from __future__ import annotations

import typer

from lankatax_ai.cli.client import logged_in_client
from lankatax_ai.cli.formatting import print_registry, print_scrape_status
from lankatax_ai.cli.jobs import submit_and_wait


def scrape(
    full: bool = typer.Option(False, "--full", help="Force re-scrape all"),
    list_urls: bool = typer.Option(False, "--list", help="Show registry URLs"),
    status: bool = typer.Option(False, "--status", help="Show scrape status"),
    no_discover: bool = typer.Option(False, "--no-discover", help="Disable PDF discovery"),
    no_wait: bool = typer.Option(False, "--no-wait", help="Return after enqueueing"),
) -> None:
    """Crawl ird.gov.lk through the API job runner."""
    client = logged_in_client()
    if list_urls:
        print_registry(client.request("GET", "/api/v1/scrape/urls", auth=True))
    elif status:
        print_scrape_status(client.request("GET", "/api/v1/scrape/status", auth=True))
    else:
        submit_and_wait(
            client,
            "/api/v1/scrape",
            {"full": full, "discover_pdfs": not no_discover},
            no_wait=no_wait,
        )
