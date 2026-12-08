"""Ingest command, backed by the API job and status endpoints."""

from __future__ import annotations

from typing import Any

import typer

from lankatax_ai.cli.client import logged_in_client
from lankatax_ai.cli.formatting import print_ingest_status
from lankatax_ai.cli.jobs import submit_and_wait


def ingest(
    all_docs: bool = typer.Option(False, "--all-docs", help="Re-ingest every document"),
    document_id: str | None = typer.Option(None, "--document-id", help="Ingest one document"),
    status: bool = typer.Option(False, "--status", help="Show ingestion status"),
    no_wait: bool = typer.Option(False, "--no-wait", help="Return after enqueueing"),
) -> None:
    """Chunk, embed and store documents through the API job runner."""
    client = logged_in_client()
    if status:
        print_ingest_status(client.request("GET", "/api/v1/ingest/status", auth=True))
        return

    payload: dict[str, Any] = {}
    if document_id:
        payload["document_id"] = document_id
    else:
        payload["target"] = "all" if all_docs else "pending"
    submit_and_wait(client, "/api/v1/ingest", payload, no_wait=no_wait)
