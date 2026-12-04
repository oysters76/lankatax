"""Ask (chat) command over the public /api/v1/ask endpoint."""

from __future__ import annotations

from typing import Any

import typer
from rich import print as rprint

from lankatax_ai.cli import config
from lankatax_ai.cli.client import ApiClient
from lankatax_ai.cli.formatting import print_ask

_QUIT = {":quit", ":q", "exit"}


def ask(
    question: str | None = typer.Argument(None, help="Question; omit for an interactive REPL"),
    temperature: float = typer.Option(0.0, "--temperature", "-t", help="Sampling temperature"),
    conversation_id: str | None = typer.Option(None, "--conversation-id", help="Resume a thread"),
) -> None:
    """Ask a tax question. The endpoint is public, so no login is needed."""
    client = ApiClient(config.api_url())
    if question:
        _ask_once(client, question, temperature, conversation_id)
        return
    _repl(client, temperature, conversation_id)


def _ask_once(
    client: ApiClient,
    question: str,
    temperature: float,
    conversation_id: str | None,
) -> str:
    payload: dict[str, Any] = {"question": question, "temperature": temperature}
    if conversation_id:
        payload["conversation_id"] = conversation_id
    body = client.request("POST", "/api/v1/ask", json_body=payload, timeout=180.0)
    print_ask(body)
    return str(body.get("conversation_id") or "")


def _repl(client: ApiClient, temperature: float, conversation_id: str | None) -> None:
    rprint("[bold green]Interactive ask REPL[/bold green] — type :quit to exit.")
    current = conversation_id
    while True:
        try:
            question = typer.prompt("> ").strip()
        except (EOFError, KeyboardInterrupt) as _:
            rprint()
            return
        if question in _QUIT or not question:
            return
        current = _ask_once(client, question, temperature, current)
