<p align="center">
  <img src="frontend/src/app/icon.png" width="88" height="88" alt="LankaTax AI logo">
</p>

<h1 align="center">LankaTax AI</h1>

<p align="center">
  <strong>Cited answers over Sri Lankan IRD documents.</strong>
</p>

<p align="center">
  <a href="LIVE_DEMO_URL">Try me</a> ·
  <a href="LOOM_URL">Walkthrough</a>
</p>
<!-- Replace LIVE_DEMO_URL and LOOM_URL before publishing. -->

<p align="center">
  <a href="https://github.com/oysters76/lankatax/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/oysters76/lankatax/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+"></a>
  <a href="https://github.com/pgvector/pgvector"><img src="https://img.shields.io/badge/Postgres-pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white" alt="Postgres and pgvector"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-yellow?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <img src="docs/landing.png" alt="LankaTax AI landing page" width="900">
</p>

Ask a question about Sri Lankan tax. You get an answer built from IRD documents, with the passage it came from attached. If the documents don't cover it, you get a refusal.

I built this because most RAG demos answer everything. A confident tax answer with no source is worse than no answer, so this one is allowed to say "I don't know". Everything else follows from that.

Under the hood it's Python 3.12, FastAPI, LangGraph, Postgres with pgvector, Hatchet for workers, and Next.js for the UI. There's a CLI too, mostly so I could test the same service functions without going through HTTP.

## How well it does

The eval runs against the real `/api/v1/ask` endpoint over a 41-case golden set. Deterministic checks grade the answer, citations, refusal and UI contract. RAGAS grades the retrieved context and the answer.

Current run:

- 41 of 42 steps pass
- every answer that cites something cites a real retrieved block
- 31 of 32 source checks pass
- 33 of 34 fact checks pass
- RAGAS faithfulness 0.970, relevancy 0.878, context precision 0.714, recall 1.000
- p95 latency 13.0 s

The one failing step is a tax-residency question. The answer cites the current 2026 TRC notice instead of the older Guide to Taxpayers, so the expected office and floor aren't there. I left it visible in the report.

The full test suite is 754 tests.

## Architecture

The API, CLI and workers all call the same service layer. FastAPI stays in `backend/api`, Hatchet in `backend/jobs`, LangGraph in `backend/chat`; `tests/test_architecture.py` fails if those leak elsewhere.

```mermaid
flowchart LR
    UI[Next.js chat] --> API[FastAPI]
    CLI[Typer CLI] --> API
    API --> G[LangGraph ask]
    G --> RET[Hybrid retrieval]
    RET --> DB[(Postgres<br/>pgvector + pg_trgm)]
    API --> H[Hatchet]
    H --> PIPE[Pipeline worker]
    PIPE --> IRD[ird.gov.lk]
    PIPE --> DB
    G --> LLM[LLM providers]
    G -. traces .-> LS[LangSmith]
```

### What happens to a question

1. The input guard checks for off-topic questions, prompt injection, PII and oversized input. PII is redacted here, before any model sees it.
2. If there's history, a small condense step turns the follow-up into a standalone question.
3. Retrieval returns evidence blocks. If the best score is below the floor, the request stops before generation.
4. The answer model gets one numbered evidence list and builds an answer from it.
5. The output guard checks that every cited number exists, that the answer cites something, and that each cited sentence is supported by the block it points at.
6. If the grounding check fails, the graph makes one stricter attempt that names the unsupported claims. A second failure becomes a refusal.

The graph itself keeps no state. History arrives in the initial state and the ask service owns persistence, so retries and refusals can't leave a half-written conversation behind.

## Ingestion

`backend/scraper/data/urls.json` has 63 IRD URLs: tax pages, guides, notices, circulars, acts, gazettes, forms, schedules and FAQs. The crawler fetches a few at a time, waits 3–5 seconds between requests, and retries 429 and 5xx responses with backoff.

PDF links found on those pages are restricted to `ird.gov.lk` and its subdomains, upgraded to https, and extracted page by page. Page markers stay in the text so citations can point at a page.

Change detection is a SHA-256 of the page text or PDF bytes. A document is re-ingested only when its hash changes. PDFs that extract as `(cid:242)` noise, private-use glyphs, almost nothing, or mostly Sinhala/Tamil get quarantined. They keep their record but get no chunks, because otherwise they keep winning retrieval slots and poisoning context.

### Chunking

One heading/section chunker, no strategy dropdown.

HTML headings and numbered sections (`PART II`, `7. Capital gains`, `7.2.12`) start a new chunk. Sections never merge across headings. Tables stay in one chunk where they fit; if they don't, they split at whole rows and repeat the header. A table row is never cut in half. Lists split at item boundaries. Every chunk repeats the document title and heading path, so a chunk pulled out of context still says what it is about.

The cap is 512 tokens. Overlap is 75 tokens, and only when an oversized paragraph has to be split. I don't overlap across sections because that just reintroduces the problem the chunker is there to solve.

### Publication dates

`documents.published_at`, `date_source` and `date_precision` come from JSON-LD, meta tags, `<time>`, visible dates, URL/title inference or PDF metadata. If there's no trustworthy date, the column stays null and filters fall back to scrape time. Scrape time is never recorded as a publication date, because a wrong date is worse than no date when ranking current material.

## Retrieval

Retrieval is hybrid: pgvector cosine search and trigram keyword search, merged 0.7/0.3. Before the final cut, it also pulls candidates whose title or heading contains the query terms, filters stale documents when newer ones compete, and nudges chunks whose heading matches what was asked. The ask path keeps eight blocks, at most four per document. Multi-query expansion and LLM reranking exist on `POST /api/v1/search` but stay off in the ask path; the extra calls cost more than they were worth here.

The embedding model is `text-embedding-3-small` at 1,536 dimensions. The index is HNSW cosine (`m=16`, `ef_construction=64`) plus a GIN trigram index on chunk text.

## API

Start at `/api/v1` and follow the links in the response.

```bash
curl -s http://localhost:8000/api/v1/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What is the VAT rate from 1 January 2024?"}'
```

`POST /api/v1/ask` is public. Search, stats, cache, job and ingest routes need a bearer token. The docs at `/docs` are bearer-guarded too unless `API_DOCS_REQUIRE_AUTH=false`.

Errors have one shape: `code`, `detail`, optional `errors`, and `links`.

## Running it

You need Docker, `uv`, Node 20+, an OpenAI key, and a Hatchet token for the API to start.

```bash
git clone https://github.com/oysters76/lankatax.git
cd lankatax
uv sync
cp .env.example .env
# fill OPENAI_API_KEY and the API_AUTH_* values
docker compose up -d db
uv run alembic upgrade head
```

Start Hatchet, create a token at `http://localhost:8888`, put it in `.env` as `HATCHET_CLIENT_TOKEN`, then:

```bash
docker compose --profile local-hatchet up -d hatchet-lite

uv run python -m lankatax_ai.backend.jobs.worker_pipeline
uv run uvicorn lankatax_ai.backend.api.asgi:app --reload
```

Frontend in another terminal:

```bash
cd frontend
npm ci
LANKATAX_API_URL=http://127.0.0.1:8000 npm run dev
```

Then seed the corpus from the repository root:

```bash
uv run lankatax login
uv run lankatax scrape
uv run lankatax ingest
```

`.env.example` has the rest of the settings. Frontend notes are in `frontend/README.md`.

## Evaluation

The golden set is versioned under `eval/datasets/`. It covers rates, thresholds, deadlines, procedures, refusals, meta answers, PII and a multi-turn case. Each run writes a Markdown report, JSON results, per-case responses and a RAGAS experiment CSV.

```bash
uv sync --group eval
uv run lankatax eval validate
uv run lankatax eval run --base-url http://127.0.0.1:8000 --ragas
```

`--no-ragas` skips the judge model and its key; deterministic gates still run. Gates cover pass rate, behavior, citations, sources, facts, latency and the RAGAS metrics. The command exits non-zero when a gate fails.

The dataset and metric definitions are in [docs/eval.md](docs/eval.md).

## Tests

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src/lankatax_ai/backend
uv run pytest -q
```

Database tests start `pgvector/pgvector:pg17` through Testcontainers, so Docker has to be running. CI runs the same commands.

## Notes

- English only. Sinhala and Tamil documents are out of scope for now.
- Quotas live in-process and the Docker image pins one API worker. That's fine for one node; horizontal scaling needs a shared limiter.
- One golden-set case still misses the expected source and location.
- This is informational, not tax or legal advice.

MIT licensed. Built by [Risira Nissanka](https://risira.dev).
