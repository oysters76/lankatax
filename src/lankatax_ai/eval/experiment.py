"""RAGAS 0.4 experiment runner with a local CSV backend.

The experiment is the source of truth for one sweep: it stores the deterministic
result and the RAGAS scores of every case as one CSV row, so a report can always
be rebuilt from it and two runs can be diffed in a spreadsheet.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

from lankatax_ai.eval.case_runner import evaluate_case
from lankatax_ai.eval.client import EvalClient
from lankatax_ai.eval.dataset import LoadedDataset
from lankatax_ai.eval.ragas_metrics import RagasScorers
from lankatax_ai.eval.types import (
    CaseResult,
    CheckResult,
    Expectation,
    GoldenCase,
    RagasScores,
    StepResult,
)

__all__ = [
    "RAGAS_ROOT",
    "build_experiment",
    "build_rows",
    "git_sha",
    "parse_rows",
    "run_experiment",
    "synthetic_error_case",
]

RAGAS_ROOT = Path("eval/ragas")


def git_sha() -> str:
    """The short commit of the working tree, or ``unknown`` outside git."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError:
        return "unknown"
    except subprocess.SubprocessError:
        return "unknown"
    sha = completed.stdout.strip()
    return sha if completed.returncode == 0 and sha else "unknown"


def build_rows(loaded: LoadedDataset) -> list[dict[str, Any]]:
    """One dataset row per case; the case travels as JSON so it round-trips."""
    return [
        {
            "case_id": case.id,
            "category": case.category,
            "case_json": case.model_dump_json(),
        }
        for case in loaded.dataset.cases
    ]


def build_experiment(
    client: EvalClient,
    ragas: RagasScorers | None,
    concurrency: int,
) -> Any:
    """Build the RAGAS experiment callable over ``(client, ragas, concurrency)``."""
    from ragas import experiment

    semaphore = asyncio.Semaphore(max(1, concurrency))

    @experiment()
    async def run_case(row: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            case = GoldenCase.model_validate_json(row["case_json"])
            try:
                result = await evaluate_case(case, client)
                scores = await ragas.score_case(case, result) if ragas is not None else None
                return {
                    "case_id": case.id,
                    "category": case.category,
                    "result_json": result.model_dump_json(),
                    "ragas_json": scores.model_dump_json() if scores is not None else "",
                    "error": "",
                }
            except Exception as error:  # noqa: BLE001 - one bad row must not fail the sweep
                return {
                    "case_id": case.id,
                    "category": case.category,
                    "result_json": "",
                    "ragas_json": "",
                    "error": f"{type(error).__name__}: {error}",
                }

    return run_case


async def run_experiment(
    loaded: LoadedDataset,
    client: EvalClient,
    ragas: RagasScorers | None,
    concurrency: int,
) -> tuple[str, Path, list[dict[str, Any]]]:
    """Save the dataset, run the experiment and return its name, path and rows."""
    from ragas import Dataset

    dataset_name = f"lankatax-ird-golden-{loaded.dataset.version}"
    rows = build_rows(loaded)
    dataset: Any = Dataset(
        name=dataset_name,
        backend="local/csv",
        root_dir=str(RAGAS_ROOT),
        data=rows,
    )
    dataset.save()

    experiment_name = f"lankatax-golden-{loaded.dataset.version}-{git_sha()[:7]}"
    runner = build_experiment(client, ragas, concurrency)
    experiment_result = await runner.arun(dataset, name=experiment_name)
    path = RAGAS_ROOT / "experiments" / f"{experiment_name}.csv"
    return experiment_name, path, [dict(row) for row in experiment_result]


def parse_rows(rows: list[dict[str, Any]], cases: list[GoldenCase]) -> list[CaseResult]:
    """Turn experiment rows back into ``CaseResult``s, keeping error rows."""
    by_id = {case.id: case for case in cases}
    results: list[CaseResult] = []
    for row in rows:
        case_id = str(row.get("case_id") or "")
        error = str(row.get("error") or "")
        if error:
            results.append(synthetic_error_case(by_id.get(case_id), case_id, error))
            continue
        try:
            result = CaseResult.model_validate_json(row["result_json"])
        except (KeyError, ValueError) as failure:
            results.append(synthetic_error_case(by_id.get(case_id), case_id, f"bad row: {failure}"))
            continue
        scores = row.get("ragas_json")
        if scores:
            try:
                result.ragas = RagasScores.model_validate_json(scores)
            except ValueError as failure:
                result.ragas = None
                results.append(
                    synthetic_error_case(by_id.get(case_id), case_id, f"bad ragas row: {failure}")
                )
                continue
        results.append(result)
    return results


def synthetic_error_case(case: GoldenCase | None, case_id: str, error: str) -> CaseResult:
    """Represent a case whose request never produced a graded result."""
    question = case.steps[0].question if case is not None and case.steps else ""
    return CaseResult(
        case_id=case_id or "unknown",
        category=case.category if case is not None else "unknown",
        steps=[
            StepResult(
                case_id=case_id or "unknown",
                category=case.category if case is not None else "unknown",
                step_index=0,
                question=question,
                expected=Expectation(),
                checks=[CheckResult(name="request", passed=False, detail=error)],
                failure_modes=["request_error"],
                error=error,
            )
        ],
    )
