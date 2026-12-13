<p align="center">
  <img src="frontend/src/app/icon.png" width="88" height="88" alt="LankaTax AI logo">
</p>

<h1 align="center">LankaTax AI</h1>

<p align="center">
  <strong>Cited answers over Sri Lankan IRD documents.</strong>
</p>

<p align="center">
  <a href="#architecture">Architecture</a> ·
  <a href="#how-an-answer-is-made">How an answer is made</a> ·
  <a href="#api">API</a> ·
  <a href="#run-it-locally">Run locally</a>
</p>

<p align="center">
  <a href="https://github.com/oysters76/lankatax/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/oysters76/lankatax/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+"></a>
  <a href="https://github.com/pgvector/pgvector"><img src="https://img.shields.io/badge/Postgres-pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white" alt="Postgres and pgvector"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-yellow?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <img src="docs/landing.png" alt="LankaTax AI landing page" width="900">
</p>

LankaTax AI answers questions about Sri Lankan taxation from IRD pages, circulars, gazettes, and PDFs. Every answer is assembled from retrieved passages, cites the passage it used, and is checked for grounding before it is returned. If the corpus does not support an answer, the service refuses rather than filling the gap from model memory.

The repository covers the full path: a registry-driven crawler, PDF ingestion with page-level citations, hybrid retrieval in Postgres, a LangGraph answer flow, a FastAPI surface, a Next.js client, and Hatchet workflows for the long-running work. The stack is Python 3.12, FastAPI, LangGraph, Postgres with pgvector, Hatchet, and Next.js 16.

## What the system enforces

These are the properties the code actually enforces, not aspirations:

| Guarantee | Enforcement |
| --- | --- |
| An answer has evidence | `assess_context` refuses when the evidence set is empty or the best hybrid score is below `ASK_MIN_SCORE` (0.2 by default). |
| Citations point at real blocks | The model sees one numbered `Evidence` list. The output guard rejects unknown numbers and answers with no citation; the service renumbers markers against that same list before returning. |
| Unsupported claims do not ship | An LLM judge checks each cited sentence against the blocks it cites. One strict retry names the unsupported claims; a second failure becomes a refusal. |
| Ask traffic is bounded | Per-client and global sliding windows (5/min, 50/day; 60/min, 1,000/day), a 16 KiB body cap, a 90 s timeout, and an 8-slot concurrency bulkhead. |
| Personal identifiers are masked | With guardrails on (the default), NIC, email, and phone patterns are redacted before the question reaches a model or the conversation store. |
| Stale cache cannot outlive the corpus | Search cache entries are scoped to a monotonic corpus epoch; a successful ingest advances it, and reads from older epochs are misses. |

## Architecture

The transport layer is thin and the domain is transport-free: the API, the CLI, and the workers call the same service functions. The graph receives retrieval as a callable, so it never imports SQLAlchemy. `tests/test_architecture.py` enforces the boundaries — FastAPI stays in `backend/api`, Hatchet in `backend/jobs`, LangGraph in `backend/chat`.

```mermaid
flowchart LR
    subgraph Clients
        UI[Next.js chat]
        CLI[Typer CLI]
    end

    API[FastAPI]
    G[LangGraph ask]
    RET[Hybrid retrieval]
    DB[(Postgres<br/>pgvector + pg_trgm)]
    H[Hatchet]
    PIPE[Pipeline worker]
    MAINT[Maintenance worker]
    IRD[ird.gov.lk<br/>pages and PDFs]
    LLM[LLM providers]
    LS[LangSmith]

    UI -->|/api/v1 rewrite| API
    CLI --> API
    API --> G
    G --> RET
    RET --> DB
    API --> H
    H --> PIPE
    H --> MAINT
    PIPE --> IRD
    PIPE --> DB
    G --> LLM
    G -. traces .-> LS
```

## How an answer is made

The ask graph is compiled once per option set and invoked with history in the initial state.

```mermaid
flowchart TD
    A[guard_input] -->|off-topic, injection, PII, too long| R[refuse]
    A -->|identity or capability| M[meta] --> F[finalize]
    A -->|allowed| C[condense] --> T[retrieve] --> S{evidence above floor?}
    S -->|no| R
    S -->|yes| N[answer] --> O{grounding check}
    O -->|grounded| F
    O -->|first failure| X[answer_strict] --> O
    O -->|second failure| R
```

The graph is stateless: conversation history arrives in the initial state, and the ask service owns persistence. Retrieval returns one `Evidence` tuple; the prompt, the citation guard, and the response all use it, so a `[n]` cannot point at a chunk the model did not see under that number. The service renumbers the markers after the guard, keeping the text and the citation array aligned.

On a grounding failure the graph makes exactly one stricter attempt that names the rejected claims. A second failure becomes a refusal. Refusals return a conversation id and a reason code but are not persisted, so the next question does not inherit a hallucinated answer.

## Corpus pipeline

The ask path uses hybrid retrieval only: four times the candidate pool from cosine and trigram search, merged 0.7/0.3, then cut to six. Multi-query expansion and LLM reranking are available on `POST /api/v1/search` but are deliberately off in the ask path, where cost and latency matter more than recall.

| Stage | Implementation |
| --- | --- |
| Registry | 63 IRD URLs across tax information, guides, notices, circulars, acts, gazettes, forms, schedules, and FAQs in `backend/scraper/data/urls.json`. |
| Fetch | Content-selector extraction with body fallback; 5 concurrent requests; 3–5 s jitter between fetches; retries with backoff for 429, 500–503, and transport errors. |
| PDFs | Links discovered on fetched pages, restricted to `ird.gov.lk` and subdomains, upgraded to https, extracted page by page with page markers. |
| Change detection | SHA-256 of page text or PDF bytes; upsert on URL; only documents whose `content_hash` differs from `ingested_hash` are pending. PDFs whose extracted text needs OCR are quarantined and receive no chunks. |
| Chunking | One heading/section chunker: HTML headings plus numbered sections (`PART II`, `7. Capital gains`), tables and lists kept whole, 512-token sections with 75-token overlap only when splitting an oversized paragraph. Every chunk repeats the document title and heading path; page ranges are preserved. |
| Publication date | `documents.published_at` and `published_source` come from JSON-LD, meta tags, `<time>`, visible dates or PDF metadata. Unknown dates stay null and filters fall back to `scraped_at`; scrape time is never recorded as a publication date. |
| Embedding | `text-embedding-3-small` (1,536 dimensions), token-bounded batches (8k), client retries, per-document commit, and a hard token budget. |
| Index | HNSW cosine index (`m=16`, `ef_construction=64`) plus a GIN trigram index on chunk text. |

## API

Start at `/api/v1` and follow the `links` in each response. Errors use one shape: `code`, `detail`, optional `errors`, and `links`.

| Access | Routes |
| --- | --- |
| Public | `GET /`, `GET /health`, `GET /api/v1`, `POST /api/v1/auth/token`, `POST /api/v1/ask` |
| Bearer | `POST /api/v1/search`, `GET /api/v1/stats`, `GET` and `DELETE /api/v1/cache`, `POST /api/v1/cache/expire` |
| Bearer | `POST` and `GET /api/v1/jobs`, `GET /api/v1/jobs/{run_id}`, `POST /api/v1/jobs/{run_id}/cancel` and `/replay` |
| Bearer | `POST /api/v1/scrape`, `GET /api/v1/scrape/urls`, `GET /api/v1/scrape/status`, `POST /api/v1/ingest`, `GET /api/v1/ingest/status`, `POST /api/v1/pipeline/refresh` |
| Guarded docs | `GET /docs`, `GET /redoc`, `GET /openapi.json` — bearer unless `API_DOCS_REQUIRE_AUTH=false` |

```bash
curl -s http://localhost:8000/api/v1/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What is the VAT rate from 1 January 2024?"}'
```

## Run it locally

Requires Docker, `uv`, Node 20+, and an OpenAI key for embeddings. Hatchet is required at API startup because the job gateway is wired into the app.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Embeddings and the default answer model (`gpt-4o-mini`). |
| `GOOGLE_API_KEY`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY` | Optional providers; set only the one you use. |
| `POSTGRES_*` | Database. For a host-run API set `POSTGRES_PORT=5433`; Compose maps `5433:5432`, while application containers override the host to `db:5432`. |
| `API_AUTH_USERNAME`, `API_AUTH_PASSWORD_HASH`, `API_AUTH_SECRET` | JWT login for protected routes. The secret must be at least 32 bytes. Set `API_DOCS_REQUIRE_AUTH=false` to use Swagger in a browser locally. |
| `HATCHET_CLIENT_TOKEN` | Required at API startup. Local workers also need `HATCHET_CLIENT_SERVER_URL=http://localhost:8888`, `HATCHET_CLIENT_HOST_PORT=localhost:7077`, and `HATCHET_CLIENT_TLS_STRATEGY=none`. |
| `LANGSMITH_*` | Optional tracing. |
| `ASK_*` | Retrieval, quota, timeout, and body limits. |

```bash
git clone https://github.com/oysters76/lankatax.git
cd lankatax
uv sync
cp .env.example .env

# Fill OPENAI_API_KEY and the API_AUTH_* values.
# For a host-run API set POSTGRES_PORT=5433 (Compose publishes 5433:5432).
# Generate the password hash and secret:
uv run python -c "from pwdlib import PasswordHash; print(PasswordHash.recommended().hash('change-me'))"
openssl rand -hex 32

docker compose up -d db
uv run alembic upgrade head
```

Then start Hatchet, create a token, and run the worker and API:

```bash
docker compose --profile local-hatchet up -d hatchet-lite
# Create a token at http://localhost:8888 and add it to .env as HATCHET_CLIENT_TOKEN.
# For host-side workers also set:
# HATCHET_CLIENT_SERVER_URL=http://localhost:8888
# HATCHET_CLIENT_HOST_PORT=localhost:7077
# HATCHET_CLIENT_TLS_STRATEGY=none

# Terminal 1
uv run python -m lankatax_ai.backend.jobs.worker_pipeline

# Terminal 2
uv run uvicorn lankatax_ai.backend.api.asgi:app --reload
```

Then the frontend:

```bash
# Terminal 3
cd frontend
npm ci
LANKATAX_API_URL=http://127.0.0.1:8000 npm run dev
```

Then seed the corpus, from the repository root:

```bash
cd ..
uv run lankatax login
uv run lankatax scrape
uv run lankatax ingest
```

`scrape` and `ingest` enqueue Hatchet jobs and wait for the pipeline worker; the API must be running. Frontend-specific build notes live in `frontend/README.md`.

Everything in Compose instead:

```bash
docker compose --profile local-hatchet up -d hatchet-lite
# Create a token at http://localhost:8888 and set HATCHET_CLIENT_TOKEN in .env.
docker compose --profile app up --build
```

UI on `:3000`, API on `:8000`, Hatchet on `:8888`.

## Evaluation

Answer quality is measured, not asserted. A versioned 41-case golden set (a manifest at `eval/datasets/ird-core-v1.yaml` plus one case file per category) drives the real `/api/v1/ask` endpoint; deterministic checks grade every answer, citation, refusal and UI contract, and RAGAS scores faithfulness, answer relevancy, factual correctness, context precision and context recall against the retrieved evidence. Results land as JSON, Markdown and a RAGAS experiment CSV, with pass/fail gates and baseline drift detection.

```bash
uv sync --group eval
uv run lankatax eval validate

# Point at a dedicated eval API process with raised ASK_RATE_LIMIT_* quotas.
uv run lankatax eval run --base-url http://127.0.0.1:8000 --ragas
```

`--no-ragas` skips the judge model and its key; the deterministic gates still apply. See [docs/eval.md](docs/eval.md) for the dataset, metric definitions, thresholds, baselines and limitations.

## Tests and CI

754 tests across 64 files. Database tests start `pgvector/pgvector:pg17` through Testcontainers, so Docker must be running. Import-boundary tests fail if FastAPI, Hatchet, or LangGraph leaks outside its adapter.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src/lankatax_ai/backend
uv run pytest -q
```

```bash
cd frontend
npm run lint
npx next typegen && npx tsc --noEmit
npm run build
```

CI runs both jobs on every push and pull request.

## Design notes

- **Corpus epochs, not cache flushes.** A successful ingest increments a singleton epoch; cache reads are scoped to it, so old results stop being served without a destructive delete.
- **Prompts are files, not strings.** Each prompt id has a manifest and versioned YAML; the loader validates variables, hashes the rendered template, and can attach id/version/hash to traces. `LANKATAX_PROMPT_SOURCE=hub` swaps the source without changing call sites.
- **The graph is stateless.** History is loaded by the service and passed in; persistence never leaks into the orchestration layer.
- **One evidence list drives prompt numbering and citations.** The service renumbers markers after the guard, so the citation array and the answer text cannot drift.
- **Quotas are in-process.** The Dockerfile pins one API worker; a shared limiter is the required change before horizontal scaling. This is a deliberate single-node tradeoff, not an oversight.
- **The API and UI boundaries are explicit.** Responses build `links` from named routes; the Next.js app has no API URL in client code and no CORS layer because it rewrites `/api/v1/*` to the API origin at build time.

## Project layout

```text
src/lankatax_ai/
  backend/api/          FastAPI routers, schemas, auth, hypermedia
  backend/chat/         LangGraph ask graph and nodes
  backend/rag/          retrieval, evidence, context, query preprocessing
  backend/ingestion/    chunkers, embedder, pipeline
  backend/scraper/      registry, crawler, PDF extraction
  backend/jobs/         Hatchet workers, workflows, policies
  backend/guardrails/   input/output guards, quotas
  backend/services/     transport-free use cases
  cli/                  Typer client
frontend/               Next.js chat UI
prompts/                versioned prompt YAML
tests/                  754 tests, fixtures, import-boundary checks
alembic/                migrations
```

MIT licensed. Built by [Risira Nissanka](https://risira.dev). The corpus is public IRD material; answers are informational and not tax advice.
