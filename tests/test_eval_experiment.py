"""RAGAS experiment runner tests: rows, CSV artefacts and error rows.

No network: the API client and the RAGAS scorer are stubs.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("ragas")

from lankatax_ai.eval import experiment as experiment_module
from lankatax_ai.eval.case_runner import evaluate_case
from lankatax_ai.eval.dataset import DEFAULT_DATASET_PATH, load_dataset
from lankatax_ai.eval.experiment import (
    build_experiment,
    build_rows,
    parse_rows,
    run_experiment,
)
from lankatax_ai.eval.types import Expectation, GoldenCase, RagasScores, Step
from tests.eval_helpers import make_case, make_response

pytestmark = pytest.mark.unit


class _StubClient:
    """Replays one good answer per step and records the conversation id used."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    async def ask(self, question: str, *, conversation_id: str | None = None) -> Any:
        self.calls.append((question, conversation_id))
        return make_response(conversation_id=conversation_id or "conv-1")


class _BoomScorer:
    async def score_case(self, case: GoldenCase, result: Any) -> RagasScores | None:
        raise RuntimeError("judge down")


def _two_step_case() -> GoldenCase:
    expect = Expectation()
    return GoldenCase(
        id="two-step-case",
        category="multi_turn",
        description="two turns",
        steps=[
            Step(question="VAT rate?", reference_answer="18%.", expect=expect),
            Step(question="When is it due?", reference_answer="The 20th.", expect=expect),
        ],
        provenance=[],
    )


async def _run(rows: list[dict[str, Any]], tmp_path: Path, **kwargs: Any) -> list[dict[str, Any]]:
    from ragas import Dataset

    dataset = Dataset(name="unit-dataset", backend="local/csv", root_dir=str(tmp_path), data=rows)
    dataset.save()
    runner = build_experiment(**kwargs)
    experiment_result = await runner.arun(dataset, name="unit-experiment")
    return [dict(row) for row in experiment_result]


def test_build_rows_emits_one_row_per_case() -> None:
    loaded = load_dataset(DEFAULT_DATASET_PATH)

    rows = build_rows(loaded)

    assert len(rows) == 41
    assert {row["case_id"] for row in rows} == {case.id for case in loaded.dataset.cases}
    restored = GoldenCase.model_validate_json(rows[0]["case_json"])
    assert restored == loaded.dataset.cases[0]


async def test_run_experiment_writes_the_dataset_and_experiment_csvs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment_module, "RAGAS_ROOT", tmp_path)
    loaded = load_dataset(DEFAULT_DATASET_PATH)

    name, path, rows = await run_experiment(loaded, _StubClient(), None, 4)  # type: ignore[arg-type]

    assert name.startswith("lankatax-golden-1.0.1-")
    assert path == tmp_path / "experiments" / f"{name}.csv"
    assert len(rows) == 41
    with path.open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == 41
    assert list(written[0]) == ["case_id", "category", "result_json", "ragas_json", "error"]

    dataset_csv = tmp_path / "datasets" / "lankatax-ird-golden-1.0.1.csv"
    with dataset_csv.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 41


async def test_an_experiment_row_carries_the_graded_result(tmp_path: Path) -> None:
    case = make_case()
    rows = await _run(
        build_rows_for([case]),
        tmp_path,
        client=_StubClient(),
        ragas=None,
        concurrency=1,
    )

    assert rows[0]["error"] == ""
    assert rows[0]["ragas_json"] == ""
    parsed = parse_rows(rows, [case])
    assert parsed[0].passed


def build_rows_for(cases: list[GoldenCase]) -> list[dict[str, Any]]:
    return [
        {
            "case_id": case.id,
            "category": case.category,
            "case_json": case.model_dump_json(),
        }
        for case in cases
    ]


async def test_the_experiment_reuses_the_conversation_across_steps(tmp_path: Path) -> None:
    client = _StubClient()

    rows = await _run(
        build_rows_for([_two_step_case()]),
        tmp_path,
        client=client,
        ragas=None,
        concurrency=1,
    )

    assert [call[1] for call in client.calls] == [None, "conv-1"]
    assert len(parse_rows(rows, [_two_step_case()])[0].steps) == 2


async def test_a_scorer_failure_becomes_an_error_row(tmp_path: Path) -> None:
    case = make_case()

    rows = await _run(
        build_rows_for([case]),
        tmp_path,
        client=_StubClient(),
        ragas=_BoomScorer(),
        concurrency=1,
    )

    assert rows[0]["result_json"] == ""
    assert "judge down" in rows[0]["error"]

    parsed = parse_rows(rows, [case])
    assert parsed[0].case_id == "vat-rate-case"
    assert parsed[0].steps[0].failure_modes == ["request_error"]
    assert not parsed[0].passed


async def test_parse_rows_attaches_the_ragas_scores() -> None:
    case = make_case()
    result = await evaluate_case(case, _StubClient())  # type: ignore[arg-type]
    scores = RagasScores(faithfulness=0.9, context_recall=0.8)
    rows = [
        {
            "case_id": case.id,
            "category": case.category,
            "result_json": result.model_dump_json(),
            "ragas_json": scores.model_dump_json(),
            "error": "",
        }
    ]

    parsed = parse_rows(rows, [case])

    assert parsed[0].ragas is not None
    assert parsed[0].ragas.faithfulness == 0.9
    assert parsed[0].ragas.context_recall == 0.8


def test_parse_rows_keeps_unreadable_rows_as_failures() -> None:
    case = make_case()
    rows = [
        {
            "case_id": case.id,
            "category": case.category,
            "result_json": "{not json",
            "ragas_json": "",
            "error": "",
        }
    ]

    parsed = parse_rows(rows, [case])

    assert not parsed[0].passed
    assert parsed[0].steps[0].error is not None
    assert "bad row" in parsed[0].steps[0].error


async def test_run_evaluation_parses_a_full_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from lankatax_ai.eval.client import EvalClient
    from lankatax_ai.eval.runner import run_evaluation

    monkeypatch.setattr(experiment_module, "RAGAS_ROOT", tmp_path)
    loaded = load_dataset(DEFAULT_DATASET_PATH)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-1",
                "answer": "The standard VAT rate is 18% [1].",
                "refused": False,
                "reason": None,
                "citations": [
                    {
                        "chunk_id": "c1",
                        "document_id": "d1",
                        "title": "Value Added Tax (VAT)",
                        "url": "https://www.ird.gov.lk/vat",
                        "snippet": "18%",
                        "score": 0.9,
                    }
                ],
                "evidence": [
                    {
                        "chunk_id": "c1",
                        "document_id": "d1",
                        "content": "From 01.01.2024 18%",
                        "score": 0.9,
                        "title": "Value Added Tax (VAT)",
                    }
                ],
                "usage": {"llm_calls": 1, "answer_chars": 34, "retrieved_chunks": 1},
                "timings": {},
                "follow_up_questions": [],
                "conversation_title": "",
            },
        )

    client = EvalClient("http://api.test", max_retries=0, transport=httpx.MockTransport(handler))
    run = await run_evaluation(
        loaded,
        base_url="http://api.test",
        ragas=None,
        concurrency=4,
        timeout=5.0,
        max_retries=0,
        client=client,
    )

    assert run.metrics.total_cases == 41
    assert run.metrics.total_steps == 42
    assert run.metadata.dataset_sha256 == loaded.sha256
    assert run.ragas_experiment_name.startswith("lankatax-golden-1.0.1-")
    assert Path(run.ragas_experiment_path).exists()
    assert "ragas_faithfulness" not in {item.name for item in run.gate.items}
    assert run.gate.passed is False
    assert run.passed is False
