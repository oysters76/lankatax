"""Login command: exchange seeded credentials for a stored bearer token."""

from __future__ import annotations

import os

import httpx
import typer
from rich import print as rprint

from lankatax_ai.cli import config


def _credential(value: str | None, env_var: str, prompt: str, *, hide: bool = False) -> str:
    if value:
        return value
    from_env = os.environ.get(env_var)
    if from_env:
        return from_env
    return str(typer.prompt(prompt, hide_input=hide))


def login(
    url: str | None = typer.Option(None, "--url", help="API base URL"),
    username: str | None = typer.Option(None, "--username", help="API username"),
    password: str | None = typer.Option(None, "--password", help="API password"),
) -> None:
    """Store an access token in ~/.lankatax.json for protected commands."""
    base_url = (url or config.api_url()).rstrip("/")
    user = _credential(username, "LANKATAX_API_USERNAME", "Username")
    secret = _credential(password, "LANKATAX_API_PASSWORD", "Password", hide=True)

    resp = httpx.post(
        f"{base_url}{config.TOKEN_URL}",
        data={"username": user, "password": secret},
        timeout=30.0,
    )
    if resp.status_code >= 400:
        rprint(f"[red]Login failed ({resp.status_code}):[/red] {resp.text}")
        raise typer.Exit(1)

    body = resp.json()
    config.save_token(str(body["access_token"]), int(body["expires_in"]))
    rprint(f"[green]✓[/green] logged in; token stored at {config.CREDENTIALS_PATH}")
