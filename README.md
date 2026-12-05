# LankaTax AI

A self-updating Sri Lanka tax knowledge base you can query. This repository
ships two artifacts:

- **`lankatax`** — a small CLI client for a hosted LankaTax API.
- **`lankatax-ai[server]`** — the backend that serves that API.

## Install the CLI

The CLI is a thin client. Its only direct runtime dependencies are `httpx`,
`typer` and `rich` — it does not pull in the backend stack (FastAPI, langchain,
Postgres drivers, …).

```console
pip install git+https://github.com/oysters76/lankatax.git
# or from a checkout:
pip install .
# or as an isolated tool:
pipx install .
```

## Point it at the API

The CLI reaches the hosted API at `http://127.0.0.1:8000` by default. Override
the endpoint with the `LANKATAX_API_URL` environment variable:

```console
export LANKATAX_API_URL=https://tax.example.com
```

You can also pass the URL explicitly when logging in.

## Usage

```console
lankatax login --url "$LANKATAX_API_URL"
lankatax search "withholding tax on contractors"
lankatax ask "Is contractor withholding tax 8% or 15%?"
lankatax --help
lankatax search --help
```

Credentials are written to `~/.lankatax.json` (mode `0600`); protected commands
attach the stored bearer token automatically. `ask` hits a public endpoint, so
no login is required for it.

## Run the server

The backend is deployed separately. From a checkout:

```console
pip install '.[server]'
uvicorn lankatax_ai.backend.api.asgi:app --host 0.0.0.0 --port 8000
```

or with Docker Compose (see `docker-compose.yml`):

```console
docker compose --profile app up
```

## Development

```console
uv sync --extra server
uv run pytest
```
