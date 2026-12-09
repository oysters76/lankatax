"""Maintenance command: sync versioned prompt files with LangSmith Hub."""

from __future__ import annotations

from typing import Annotated

import typer
from rich import print as rprint

from lankatax_ai.backend.rag.prompts import PromptError, sync_prompt_files

prompts_app = typer.Typer(help="Manage versioned prompt files in LangSmith Hub.")

_ACTIONS = {
    "created": "green",
    "committed": "green",
    "tagged": "green",
    "updated": "yellow",
    "retagged": "yellow",
    "would create": "cyan",
    "would commit": "cyan",
    "would tag": "cyan",
    "would move tag": "cyan",
    "conflict": "red",
    "unchanged": "dim",
}


@prompts_app.command("sync")
def sync(
    prompt: Annotated[
        list[str] | None,
        typer.Option("--prompt", "-p", help="Prompt id to sync; repeatable. Defaults to all."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Move an existing version tag to the local content."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Report changes without writing to LangSmith."),
    ] = False,
) -> None:
    """Push local prompts to the hub and pin each file's version as a commit tag."""
    try:
        results = sync_prompt_files(prompt_ids=prompt, force=force, dry_run=dry_run)
    except PromptError as exc:
        rprint(f"[red]Prompt sync failed:[/red] {exc}")
        raise typer.Exit(1) from exc

    if not results:
        rprint("[yellow]No prompt files found.[/yellow]")
        return

    for result in results:
        color = _ACTIONS.get(result.action, "white")
        suffix = f" — {result.detail}" if result.detail else ""
        rprint(f"[{color}]{result.action:<13}[/] {result.prompt_id}@{result.version}{suffix}")

    changed = sum(result.action != "unchanged" for result in results)
    verb = "would change" if dry_run else "changed"
    rprint(f"[bold]{len(results)} prompt versions, {changed} {verb}.[/bold]")
