"""A small synchronous HTTP client for the LankaTax API."""

from __future__ import annotations

from typing import Any

import httpx
from rich import print as rprint

from lankatax_ai.cli import config


class ApiError(Exception):
    """An error response from the API, already shaped into ``code`` + ``detail``."""

    def __init__(self, status_code: int, code: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail


class ApiClient:
    """Synchronous client; attaches the bearer token to protected calls."""

    def __init__(self, base_url: str, token: str | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token

    def request(
        self,
        method: str,
        path: str,
        *,
        auth: bool = False,
        json_body: dict[str, Any] | None = None,
        form: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        """Issue one request and return its JSON body as a mapping."""
        headers: dict[str, str] = {}
        if auth and self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        resp = httpx.request(
            method,
            f"{self._base_url}{path}",
            json=json_body,
            data=form,
            headers=headers,
            timeout=timeout,
        )
        return self._handle(resp)

    def _handle(self, resp: httpx.Response) -> dict[str, Any]:
        body = _json_body(resp)
        if resp.status_code >= 400:
            code = body.get("code", "http_error")
            detail = body.get("detail", resp.text)
            if resp.status_code == 401:
                rprint("[red]Authentication failed — run `lankatax login`.[/red]")
            raise ApiError(resp.status_code, str(code), str(detail))
        if resp.status_code == 204:
            return {}
        return body


def _json_body(resp: httpx.Response) -> dict[str, Any]:
    try:
        data = resp.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def logged_in_client(base_url: str | None = None) -> ApiClient:
    """Build a client, warning when no valid token is stored."""
    url = base_url or config.api_url()
    stored = config.load_token()
    if stored is None:
        rprint("[yellow]No valid token — run `lankatax login` before protected commands.[/yellow]")
        return ApiClient(url)
    token = stored.get("access_token")
    return ApiClient(url, token if isinstance(token, str) else None)
