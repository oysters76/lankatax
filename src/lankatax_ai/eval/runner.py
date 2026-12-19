"""Orchestrate one evaluation run: health, experiment, grading, gates, baseline."""

from __future__ import annotations

import platform
import time
import uuid
from datetime import UTC, datetime

from lankatax_ai.backend.config import settings
from lankatax_ai.eval.client import EvalClient
from lankatax_ai.eval.dataset import LoadedDataset
from lankatax_ai.eval.errors import EvalRateLimitError
from lankatax_ai.eval.experiment import git_sha, parse_rows, run_experiment
from lankatax_ai.eval.metrics import build_gate, compare_to_baseline, compute_metrics
from lankatax_ai.eval.ragas_metrics import RagasScorers
from lankatax_ai.eval.types import Baseline, BaselineComparison, RunMetadata, RunResult

__all__ = ["run_evaluation"]

_TEMPERATURE = 0.0


async def run_evaluation(
    dataset: LoadedDataset,
    *,
    base_url: str,
    ragas: RagasScorers | None,
    concurrency: int,
    timeout: float,
    max_retries: int,
    client: EvalClient | None = None,
    baseline: Baseline | None = None,
    max_drop: float = 0.05,
    ragas_model: str | None = None,
    ragas_embedding_model: str | None = None,
    proxy_secret: str | None = None,
) -> RunResult:
    """Run every case through the API, grade it, and build the run result."""
    owns_client = client is None
    active = client or EvalClient(
        base_url, timeout=timeout, max_retries=max_retries, proxy_secret=proxy_secret
    )
    started_at = datetime.now(UTC)
    started = time.perf_counter()

    try:
        await active.health()
        experiment_name, experiment_path, rows = await run_experiment(
            dataset, active, ragas, concurrency
        )
        if active.aborted:
            raise EvalRateLimitError(
                "The API rate-limited the evaluation; no usable experiment was produced."
            )

        cases = parse_rows(rows, dataset.dataset.cases)
        metrics = compute_metrics(cases)
        gate = build_gate(metrics, ragas_enabled=ragas is not None)
        comparison = (
            compare_to_baseline(
                metrics,
                baseline,
                dataset_sha256=dataset.sha256,
                max_drop=max_drop,
            )
            if baseline is not None
            else BaselineComparison()
        )
        finished_at = datetime.now(UTC)
        metadata = RunMetadata(
            run_id=uuid.uuid4().hex[:12],
            started_at=started_at,
            finished_at=finished_at,
            duration_seconds=round(time.perf_counter() - started, 3),
            base_url=base_url,
            git_sha=git_sha(),
            python_version=platform.python_version(),
            dataset_name=dataset.dataset.name,
            dataset_version=dataset.dataset.version,
            dataset_sha256=dataset.sha256,
            source_snapshot=dataset.dataset.source_snapshot,
            ragas_enabled=ragas is not None,
            ragas_model=ragas_model or settings.eval_ragas_model,
            ragas_embedding_model=ragas_embedding_model or settings.eval_ragas_embedding_model,
            concurrency=concurrency,
            temperature=_TEMPERATURE,
        )
        return RunResult(
            metadata=metadata,
            cases=cases,
            metrics=metrics,
            gate=gate,
            baseline_comparison=comparison,
            ragas_experiment_name=experiment_name,
            ragas_experiment_path=str(experiment_path),
        )
    finally:
        if owns_client:
            await active.aclose()
