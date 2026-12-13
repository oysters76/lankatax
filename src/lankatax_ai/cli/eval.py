"""``lankatax eval`` — validate, list and run the golden-set evaluation."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer

from lankatax_ai.backend.config import settings
from lankatax_ai.backend.llm import ProviderConfigurationError, validate_provider
from lankatax_ai.backend.types import LlmProvider
from lankatax_ai.eval.dataset import DEFAULT_DATASET_PATH, LoadedDataset, load_dataset
from lankatax_ai.eval.errors import DatasetError, EvalError
from lankatax_ai.eval.metrics import make_baseline
from lankatax_ai.eval.report import write_report
from lankatax_ai.eval.runner import run_evaluation
from lankatax_ai.eval.types import Baseline

eval_app = typer.Typer(
    name="eval",
    help="Golden-set evaluation of the ask endpoint (RAGAS metrics optional).",
    no_args_is_help=True,
)

_INSTALL_HINT = "Install the eval group: uv sync --group eval"
_KEY_HINT = "Set OPENAI_API_KEY or rerun with --no-ragas"
_DEFAULT_REPORTS = Path("eval/reports")


@eval_app.command("validate")
def validate(
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Dataset YAML"),
) -> None:
    """Check the dataset against the golden-set schema."""
    try:
        loaded = load_dataset(_path(dataset) or DEFAULT_DATASET_PATH)
    except DatasetError as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    typer.echo(_summary(loaded))


@eval_app.command("list")
def list_cases(
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Dataset YAML"),
    category: str | None = typer.Option(None, "--category", "-c", help="Filter by category"),
) -> None:
    """Print every case with its category and first question."""
    try:
        loaded = load_dataset(_path(dataset) or DEFAULT_DATASET_PATH)
    except DatasetError as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error

    rows = [case for case in loaded.dataset.cases if category is None or case.category == category]
    width = max((len(case.id) for case in rows), default=2)
    typer.echo(f"{'ID'.ljust(width)}  {'CATEGORY':<12}  STEPS  QUESTION")
    for case in rows:
        question = case.steps[0].question if case.steps else ""
        typer.echo(f"{case.id.ljust(width)}  {case.category:<12}  {len(case.steps):<5}  {question}")
    typer.echo(f"\n{len(rows)} cases")


@eval_app.command("run")
def run(
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Dataset YAML"),
    base_url: str | None = typer.Option(None, "--base-url", help="API base URL"),
    ragas: bool = typer.Option(True, "--ragas/--no-ragas", help="Score the answers with RAGAS"),
    ragas_model: str | None = typer.Option(None, "--ragas-model", help="RAGAS judge model"),
    ragas_embedding_model: str | None = typer.Option(
        None, "--ragas-embedding-model", help="RAGAS embedding model"
    ),
    ragas_timeout: float | None = typer.Option(
        None, "--ragas-timeout", min=1.0, help="Per-call timeout for the RAGAS judge (s)"
    ),
    concurrency: int | None = typer.Option(
        None, "--concurrency", min=1, max=8, help="Concurrent cases"
    ),
    timeout: float | None = typer.Option(
        None, "--timeout", min=1.0, help="Per-request timeout for /api/v1/ask (s)"
    ),
    max_retries: int | None = typer.Option(
        None, "--max-retries", min=0, max=10, help="Retries per request"
    ),
    output_dir: str | None = typer.Option(None, "--output-dir", help="Report parent directory"),
    label: str = typer.Option("run", "--label", help="Report directory suffix"),
    baseline_path: str | None = typer.Option(
        None, "--baseline", help="Baseline JSON to compare against"
    ),
    write_baseline_path: str | None = typer.Option(
        None, "--write-baseline", help="Write the baseline here when the run passes"
    ),
    max_drop: float = typer.Option(
        0.05, "--max-drop", min=0.0, max=1.0, help="Allowed drop vs the baseline"
    ),
) -> None:
    """Run every case against the API, write reports and apply the gates."""
    model = ragas_model or settings.eval_ragas_model
    embedding_model = ragas_embedding_model or settings.eval_ragas_embedding_model
    request_timeout = settings.eval_request_timeout_seconds if timeout is None else timeout
    judge_timeout = (
        settings.eval_request_timeout_seconds if ragas_timeout is None else ragas_timeout
    )
    retries = settings.eval_max_retries if max_retries is None else max_retries
    parallel = settings.eval_concurrency if concurrency is None else concurrency
    endpoint = base_url or settings.eval_base_url
    reports = _path(output_dir) or _DEFAULT_REPORTS

    try:
        import ragas as _ragas  # noqa: F401 - the experiment runner lives in RAGAS
    except ImportError as error:
        typer.echo(_INSTALL_HINT)
        raise typer.Exit(code=2) from error

    if ragas:
        # Only the RAGAS path uses a model from this process; with --no-ragas the
        # harness is a pure HTTP client and needs no key.
        try:
            validate_provider(LlmProvider.openai)
        except ProviderConfigurationError as error:
            typer.echo(f"{_KEY_HINT} ({error})")
            raise typer.Exit(code=2) from error

    try:
        loaded = load_dataset(_path(dataset) or DEFAULT_DATASET_PATH)
    except DatasetError as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error

    baseline: Baseline | None = None
    if baseline_path:
        try:
            baseline = Baseline.model_validate_json(Path(baseline_path).read_text(encoding="utf-8"))
        except OSError as error:
            typer.echo(f"cannot read baseline {baseline_path}: {error}")
            raise typer.Exit(code=2) from error
        except ValueError as error:
            typer.echo(f"baseline {baseline_path} is not a valid baseline: {error}")
            raise typer.Exit(code=2) from error

    scorers = None
    if ragas:
        from lankatax_ai.eval.ragas_metrics import RagasScorers

        scorers = RagasScorers(
            model=model,
            embedding_model=embedding_model,
            timeout=judge_timeout,
            max_retries=retries,
        )

    typer.echo(f"Running {len(loaded.dataset.cases)} cases against {endpoint} …")
    try:
        result = asyncio.run(
            run_evaluation(
                loaded,
                base_url=endpoint,
                ragas=scorers,
                concurrency=parallel,
                timeout=request_timeout,
                max_retries=retries,
                baseline=baseline,
                max_drop=max_drop,
                ragas_model=model,
                ragas_embedding_model=embedding_model,
            )
        )
    except EvalError as error:
        typer.echo(str(error))
        raise typer.Exit(code=2) from error

    try:
        directory = write_report(result, output_dir=reports, label=label)
    except OSError as error:
        typer.echo(f"cannot write the report under {reports}: {error}")
        raise typer.Exit(code=2) from error
    typer.echo(f"Report: {directory / 'report.md'}")
    if result.ragas_experiment_name:
        typer.echo(f"RAGAS experiment: {result.ragas_experiment_path}")

    for gate in result.gate.items:
        if not gate.passed:
            comparator = ">=" if gate.higher_is_better else "<="
            typer.echo(
                f"gate failed: {gate.name}={gate.value} (needs {comparator} {gate.threshold})"
            )
    if result.baseline_comparison.skipped:
        typer.echo(f"baseline skipped: {result.baseline_comparison.reason}")
    for drift in result.baseline_comparison.items:
        if not drift.passed:
            typer.echo(
                f"regression: {drift.name} {drift.current} < floor {drift.allowed_floor} "
                f"(baseline {drift.baseline})"
            )

    retrieval_misses = sum(
        1
        for case in result.cases
        for step in case.steps
        if any(c.name == "facts_in_context" and not c.passed for c in step.checks)
    )
    generation_misses = sum(
        1
        for case in result.cases
        for step in case.steps
        if any(c.name == "facts" and not c.passed for c in step.checks)
    )
    typer.echo(
        f"fact misses: {retrieval_misses} never retrieved, "
        f"{generation_misses} retrieved but not used"
    )

    ragas_errors = sorted(
        {problem for case in result.cases if case.ragas for problem in case.ragas.errors}
    )
    for problem in ragas_errors[:3]:
        typer.echo(f"ragas error: {problem}")
    if len(ragas_errors) > 3:
        typer.echo(f"ragas error: … and {len(ragas_errors) - 3} more distinct errors")

    if not result.passed:
        typer.echo("FAIL")
        raise typer.Exit(code=1)

    typer.echo("PASS")
    if write_baseline_path:
        baseline_doc = make_baseline(
            result.metrics,
            dataset_sha256=result.metadata.dataset_sha256,
            dataset_version=result.metadata.dataset_version,
        )
        target = Path(write_baseline_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(baseline_doc.model_dump_json(indent=2), encoding="utf-8")
        typer.echo(f"Baseline: {target}")


def _path(value: str | None) -> Path | None:
    return Path(value) if value else None


def _summary(loaded: LoadedDataset) -> str:
    steps = sum(len(case.steps) for case in loaded.dataset.cases)
    return f"{len(loaded.dataset.cases)} cases, {steps} steps; sha256 {loaded.sha256}; OK"
