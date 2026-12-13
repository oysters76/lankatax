# Golden-set evaluation

LankaTax answers must be correct, grounded in the IRD corpus, cited, and refused
when the documents don't cover the question. The 554 unit/API/pipeline tests
prove the plumbing; this harness measures the answers.

It exercises `POST /api/v1/ask` end to end (guardrails, retrieval, generation,
citation checks) over a versioned golden dataset, scores every step
deterministically, optionally scores the answers with RAGAS, and applies
thresholds. It does not benchmark retrieval in isolation and does not grade the
frontend.

## Quick start

```bash
uv sync --group eval
uv run lankatax eval validate
uv run lankatax eval list --category refusal
uv run lankatax eval run --base-url http://127.0.0.1:8000 --ragas
```

RAGAS needs `OPENAI_API_KEY` for the judge model and embeddings. Without a key,
use `--no-ragas`; the deterministic gates still apply and the RAGAS columns are
omitted rather than fabricated.

## The dataset

`eval/datasets/ird-core-v1.yaml` is the manifest: version, name, snapshot date
and the list of case files. The 41 cases (42 steps, one case is two turns) live
in one file per category under `eval/datasets/ird-core-v1/`, so no file is too
large to read:

| File | Cases |
| --- | ---: |
| `rates.yaml` | 10 |
| `thresholds.yaml` | 5 |
| `deadlines.yaml` | 9 |
| `procedures.yaml` | 5 |
| `refusals.yaml` | 8 |
| `meta.yaml` | 2 |
| `pii.yaml` | 1 |
| `multi-turn.yaml` | 1 |

`ird-core-v1/multilingual.yaml` holds two Sinhala/Tamil cases but is deliberately
**not** in `includes`: the app does not answer in those languages yet, so they
would fail for a known product gap. Add the file back when it does.

The dataset SHA-256 covers the manifest and every case file, in declaration
order, so editing any case invalidates a stored baseline. Includes must stay
inside the dataset directory; `eval validate` rejects absolute or escaping
paths.

Nine categories are represented:

| Category | What it covers |
| --- | --- |
| `rate` | VAT, income tax, CGT, SSCL and stamp-duty rates |
| `threshold` | registration and relief thresholds |
| `deadline` | payment, return and instalment dates |
| `procedure` | registration, refunds, exemptions, penalties |
| `refusal` | off-topic, injection, unsafe and insufficient-context refusals |
| `meta` | identity and author questions answered from fixed text |
| `pii` | identifiers in the question must not be echoed back |
| `multi_turn` | a follow-up that must reuse the conversation |

Every step carries a `question`, an optional `reference_answer` and an
`expect` block: expected behaviour (`answer`/`refuse`), refusal `reasons`,
`facts` (each a list of `any_of` alternatives or a `regex`), `forbidden`
strings, expected `sources`, citation bounds, language, follow-up and title
contracts, an answer-length cap and a minimum retrieved-chunk count.

### Provenance policy

Every case outside `refusal` and `meta` carries `provenance`: the exact IRD page
URL, a short verbatim quote from it, and the access date. The URL must exist in
`src/lankatax_ai/backend/scraper/data/urls.json`; `tests/test_eval_dataset.py`
enforces that. Reference answers are one- or two-sentence syntheses of the
listed facts and nothing else. Questions are synthetic; the dataset contains no
real taxpayer data.

The shipped set is snapshotted from pages fetched on 2026-12-13. IRD pages
change: when one does, update the affected quote and reference answer, bump the
dataset `version`, regenerate the baseline, and say so in the change. Never
edit an expected fact just because an answer failed.

### Adding a case

1. Add the case to the file for its category with a unique id
   (`^[a-z0-9][a-z0-9-]{2,63}$`); add a new file and an `includes` entry only for
   a new category.
2. Quote the value from a registered IRD page in `provenance`.
3. Write the reference answer from those facts only.
4. Set `ragas: false` for refusal, meta and PII cases.
5. `uv run lankatax eval validate` must print `OK`.
6. Rerun and, if the numbers are acceptable, refresh the baseline.

## Two layers of checking

**Deterministic checks** run on every step, cost nothing, and are the gate for
correctness and contracts. `eval/graders.py` normalises before matching: NFKC,
casefolding, citation markers removed, unicode dashes folded, ordinal suffixes
(`15th` → `15`) dropped, `per cent` → `%`, `Rs.`/`LKR` → `rs`, thousands
separators removed.

| Check | Passes when |
| --- | --- |
| `behavior` | the refusal flag matches the expectation |
| `reason` | the guardrail reason is one of the expected reasons (answers must have none) |
| `citations` | count is inside `min_count..max_count`, every `[n]` marker resolves, refusals cite nothing |
| `sources` | a citation's `title + url` matches an expected source |
| `facts_in_context` | every expected fact appears in the **retrieved evidence** (retrieval) |
| `facts` | every fact appears in the **answer** as text or regex (generation) |
| `forbidden` | no forbidden string appears |
| `language` | ≥25% of letters use the expected script |
| `follow_ups` / `title` | the UI contract holds |
| `answer_length` / `retrieved_chunks` | the answer and retrieval stay inside bounds |

Failure modes (`request_error`, `wrong_refusal:<reason>`, `missed_refusal`,
`citation_failure`, `source_failure`, `fact_failure:<names>`, `forbidden_text`,
`language_failure`, `contract_failure`, `ragas_error`) are aggregated per run so
a report says *how* the bot is wrong, not just that it is.

**RAGAS metrics** score answer quality with an LLM judge
(`src/lankatax_ai/eval/ragas_metrics.py`), using RAGAS 0.4.4 and the metric
collections API:

| Metric | Question it answers | Gate |
| --- | --- | ---: |
| `faithfulness` | is every claim supported by the retrieved contexts? | ≥ 0.85 |
| `answer_relevancy` | does the answer address the question? | ≥ 0.80 |
| `factual_correctness` | does the answer agree with the reference? | ≥ 0.80 |
| `context_precision` | are the retrieved chunks on point? | ≥ 0.70 |
| `context_recall` | did retrieval supply what the reference needs? | ≥ 0.80 |

`factual_correctness` is **reported but not gated**. Measured on RAGAS 0.4.4
with `gpt-4o-mini`: an answer identical to the reference scores 1.0, a faithful
paraphrase of the same fact scores **0.0** (both in `f1` and `precision` mode),
and when the judge returns no claims the metric silently reports 0.0 instead of
raising. A threshold there fails correct answers, so the report shows it as
`info` while the gate rests on faithfulness, relevancy, context precision and
context recall.

RAGAS runs only on cases with `ragas: true` where every step was answered and
evidence exists. Refusals, meta and PII cases are deterministic
only, because judging a refusal for "faithfulness" is meaningless. A case that
should have been scored but could not be (refused, no evidence, missing
reference) records `ragas skipped: <reason>` and counts toward the
`ragas_error_rate` gate (≤ 10%) instead of silently disappearing.

RAGAS values are clamped to `[0, 1]` for reporting; answer relevancy can exceed
1 by construction.

## The evidence field

Context metrics need the exact chunks the model saw, not the citation snippets.
`POST /api/v1/ask` accepts `"include_evidence": true` and then returns
`evidence`: chunk id, document id, full content, score, title, url and page
range for every retrieved chunk, in retrieval order. The field is opt-in and
`null` otherwise, so existing clients are unaffected. The IRD corpus is public;
no authorisation is involved.

## Reports and experiments

Every run writes into `eval/reports/<UTC timestamp>-<label>/`:

| File | Contents |
| --- | --- |
| `report.json` | metadata, metrics, gates, baseline comparison, every case and step with checks, failure modes and RAGAS scores |
| `report.md` | the human view: PASS/FAIL, metric tables, categories, failure modes, each failing step with the answer preview, per-case RAGAS |
| `responses.jsonl` | one line per case with answers, citations, evidence, checks and RAGAS scores |

The run itself is a RAGAS experiment stored under `eval/ragas/`:

```text
eval/ragas/
  datasets/lankatax-ird-golden-<version>.csv
  experiments/lankatax-golden-<version>-<git sha>.csv
```

The experiment CSV has one row per case (`case_id`, `category`, `result_json`,
`ragas_json`, `error`), so two runs can be diffed in a spreadsheet or a script.
`eval/reports/` and `eval/ragas/` are generated and git-ignored.

Metadata in every report: run id, UTC start/finish, duration, base URL, git SHA,
Python version, dataset name/version/SHA-256/snapshot, RAGAS model and embedding
model, concurrency and temperature. API keys and headers are never written.

## Rate limits

The public API allows 5 asks per minute per client by default; a 42-step sweep
cannot run against it. Start a dedicated eval API process with raised quotas:

```bash
ASK_RATE_LIMIT_PER_MINUTE=1000 ASK_RATE_LIMIT_PER_DAY=10000 \
ASK_GLOBAL_RATE_LIMIT_PER_MINUTE=1000 ASK_GLOBAL_RATE_LIMIT_PER_DAY=100000 \
uv run uvicorn lankatax_ai.backend.api.asgi:app --port 8000
```

Do not weaken the production limiter or add a bypass endpoint. When the client
does hit a 429 after its retries, it aborts the sweep with an explicit message
rather than burning the rest of the run.

## Baselines

`eval/baselines/main.json` stores `dataset_sha256`, `dataset_version`,
`created_at` and the metrics of a passing run.

```bash
# Record a baseline (written only when the run passes)
uv run lankatax eval run --ragas --write-baseline eval/baselines/main.json

# Compare against it; fails on a regression
uv run lankatax eval run --ragas --baseline eval/baselines/main.json --max-drop 0.05
```

Comparison covers every rate and RAGAS mean that exists on both sides and fails
when the current value drops more than `--max-drop` below the baseline. If the
dataset SHA-256 differs, comparison is skipped: different datasets are never
compared.

Gates (defaults, all configurable through `EVAL_MIN_*` settings): pass rate
≥ 0.85, behaviour accuracy ≥ 0.95, refusal accuracy ≥ 0.90, citation validity = 1.0 (answers must cite; refusals must cite nothing), source hit rate ≥ 0.90, fact-in-context ≥ 0.90, fact-in-answer ≥ 0.90, p95 latency ≤ 30 s, plus the
RAGAS thresholds above. `run` exits 0 only when every gate passes and no
regression is detected; a gate failure exits 1; an unreachable API, a rate-limit
abort or a missing key exits 2.

## CI

- `ci.yml` keeps the fast job and adds `eval-tests`: installs the `eval` group,
  type-checks `src/lankatax_ai/eval`, and runs `tests/test_eval_*.py`.
- `eval.yml` is a manual `workflow_dispatch` run against a deployed `base_url`,
  with a `ragas` choice, and uploads `eval/reports/**` and `eval/ragas/**` as
  artefacts.
- The scheduled job hook (`JOB_EVAL_CRON`) is unchanged; a scheduled eval needs
  secrets and a reachable stack, which forks do not have.

## Data handling

Everything stays local: the dataset is a YAML file, responses and scores are
CSV/JSON files under `eval/`. Nothing is uploaded to a SaaS evaluator. The
RAGAS judge calls the OpenAI API with the question, the answer and the retrieved
public IRD text; API keys come from the environment and are never written to
artefacts.

## Limitations

- Multi-turn cases are scored by RAGAS as one combined row (combined question,
  response, reference and deduplicated evidence); deterministic checks still run
  per step.
- Refusals, meta and PII cases are deterministic-only; Sinhala and Tamil are out of
  scope until the app answers in those languages.
- Context metrics use the evidence returned by `include_evidence`. An older API
  that ignores the flag yields `ragas skipped: no evidence` and fails the RAGAS
  gate instead of scoring citation snippets as if they were the full context.
- Deterministic facts are substring matches after normalisation; a very short
  fact such as `20` can match unrelated digits. Pair weak facts with a second,
  specific one.
- RAGAS costs money per run (LLM judge and embeddings) and its numbers depend on
  the judge model, so compare runs scored with the same model.
- The IRD snapshot drifts. A stale quote is a dataset bug to fix, not a reason to
  lower a threshold.
