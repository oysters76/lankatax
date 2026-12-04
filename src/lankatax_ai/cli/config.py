"""Base URL, credential and token handling for the API-backed CLI."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

DEFAULT_API_URL = "http://127.0.0.1:8000"
CREDENTIALS_PATH = Path.home() / ".lankatax.json"

TOKEN_URL = "/api/v1/auth/token"


def api_url() -> str:
    """Resolve the API base URL; the env var overrides the default."""
    return os.environ.get("LANKATAX_API_URL", DEFAULT_API_URL).rstrip("/")


def load_token() -> dict[str, Any] | None:
    """Return the stored token, or ``None`` when absent, malformed or expired."""
    try:
        data: Any = json.loads(CREDENTIALS_PATH.read_text())
    except (OSError, ValueError) as _:
        return None
    if not isinstance(data, dict) or "access_token" not in data:
        return None
    if float(data.get("expires_at", 0.0)) < time.time():
        return None
    return data


def save_token(access_token: str, expires_in: int) -> None:
    """Persist the token and its expiry, readable only by the owner."""
    payload = {
        "access_token": access_token,
        "expires_at": time.time() + float(expires_in),
    }
    CREDENTIALS_PATH.write_text(json.dumps(payload))
    CREDENTIALS_PATH.chmod(0o600)
