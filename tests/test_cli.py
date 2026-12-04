"""End-to-end CLI tests: the real ``lankatax`` binary against a fake-backed API.

The server is a real FastAPI app whose collaborators are all faked (see
``tests.test_api``), served over HTTP on an ephemeral port. The CLI runs as a
subprocess pointed at it, so argument parsing, the token file, real HTTP,
response rendering and exit codes are exercised for real.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn

from lankatax_ai.backend.api import create_app
from tests.test_api import AUTH, PASSWORD, USERNAME, _harness

pytestmark = pytest.mark.cli


@pytest.fixture(scope="module")
def api_url() -> Iterator[str]:
    app = create_app(api_deps=_harness().deps, auth_config=AUTH)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    _wait_ready(base)
    yield base

    server.should_exit = True
    thread.join(timeout=5)


def _wait_ready(base: str) -> None:
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise RuntimeError("API did not become ready")


def _run(tmp_path, api_url: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "HOME": str(tmp_path), "LANKATAX_API_URL": api_url}
    return subprocess.run(
        [sys.executable, "-m", "lankatax_ai.cli.main", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _login(tmp_path, api_url: str) -> None:
    r = _run(tmp_path, api_url, "login", "--username", USERNAME, "--password", PASSWORD)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / ".lankatax.json").exists()


def test_login_stores_token(tmp_path, api_url):
    _login(tmp_path, api_url)


def test_protected_command_without_login_fails(tmp_path, api_url):
    r = _run(tmp_path, api_url, "search", "PAYE")
    assert r.returncode != 0
    assert "login" in (r.stdout + r.stderr).lower()


def test_search_end_to_end(tmp_path, api_url):
    _login(tmp_path, api_url)
    r = _run(tmp_path, api_url, "search", "PAYE")
    assert r.returncode == 0, r.stderr
    assert "Search Results" in r.stdout
    assert "PAYE guide" in r.stdout


def test_search_rejects_bad_mode(tmp_path, api_url):
    _login(tmp_path, api_url)
    r = _run(tmp_path, api_url, "search", "PAYE", "--mode", "bogus")
    assert r.returncode != 0
    assert "bogus" in (r.stdout + r.stderr)


def test_ask_end_to_end(tmp_path, api_url):
    r = _run(tmp_path, api_url, "ask", "How is PAYE withheld?")
    assert r.returncode == 0, r.stderr
    assert "Employers withhold it monthly" in r.stdout
    assert "PAYE guide" in r.stdout


def test_scrape_no_wait_returns_run_id(tmp_path, api_url):
    _login(tmp_path, api_url)
    r = _run(tmp_path, api_url, "scrape", "--no-wait")
    assert r.returncode == 0, r.stderr
    assert "run-1" in r.stdout


def test_scrape_polls_to_completion(tmp_path, api_url):
    _login(tmp_path, api_url)
    r = _run(tmp_path, api_url, "scrape")
    assert r.returncode == 0, r.stderr
    assert "succeeded" in r.stdout


def test_cache_stats_and_clear(tmp_path, api_url):
    _login(tmp_path, api_url)
    r = _run(tmp_path, api_url, "cache", "--stats")
    assert r.returncode == 0, r.stderr
    assert "Cache Statistics" in r.stdout

    r = _run(tmp_path, api_url, "cache", "--clear")
    assert r.returncode == 0, r.stderr
    assert "Cleared 7" in r.stdout
