"""Submit-and-poll helpers for asynchronous API jobs."""

from __future__ import annotations

import time
from typing import Any

from rich import print as rprint

from lankatax_ai.cli.client import ApiClient
from lankatax_ai.cli.formatting import print_job_details

TERMINAL_STATUSES = frozenset({"succeeded", "succeeded_with_errors", "failed", "cancelled"})


def submit_and_wait(
    client: ApiClient,
    path: str,
    payload: dict[str, Any],
    *,
    interval: float = 2.0,
    no_wait: bool = False,
) -> None:
    """POST a job, then poll ``GET /api/v1/jobs/{run_id}`` until it finishes."""
    receipt = client.request("POST", path, auth=True, json_body=payload)
    run_id = str(receipt.get("run_id", ""))
    if not run_id:
        rprint("[red]Server returned no run_id.[/red]")
        return

    if receipt.get("reused"):
        rprint(f"[dim]Idempotent replay — job {run_id} was already queued.[/dim]")

    if no_wait:
        rprint(f"[green]✓[/green] queued job [bold]{run_id}[/bold]")
        rprint(f"[dim]Poll it with: GET /api/v1/jobs/{run_id}[/dim]")
        return

    rprint(f"[bold]Job {run_id}[/bold] — waiting for completion")
    while True:
        job = client.request("GET", f"/api/v1/jobs/{run_id}", auth=True)
        status = str(job.get("status", "unknown"))
        if status in TERMINAL_STATUSES:
            print_job_details(job)
            return
        rprint(f"  [dim]… {status}[/dim]")
        time.sleep(interval)
