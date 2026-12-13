"""Report writer tests: JSON, Markdown and JSONL artefacts."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from lankatax_ai.eval.report import write_report
from lankatax_ai.eval.types import (
    BaselineComparison,
    CaseResult,
    CheckResult,
    Gate,
    GateItem,
    Metrics,
    RagasScores,
    RunMetadata,
    RunResult,
)
from tests.eval_helpers import make_response, make_step_result

pytestmark = pytest.mark.unit

SHA = "a" * 64


def _metadata(**overrides: object) -> RunMetadata:
    now = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)
    payload = {
        "run_id": "run-1",
        "started_at": now,
        "finished_at": now,
        "duration_seconds": 12.5,
        "base_url": "http://localhost:8000",
        "git_sha": "abc1234",
        "python_version": "3.12.14",
        "dataset_name": "IRD Sri Lanka golden set",
        "dataset_version": "1.0.0",
        "dataset_sha256": SHA,
        "source_snapshot": date(2026, 12, 13),
        "ragas_enabled": True,
        "ragas_model": "gpt-4o-mini",
        "ragas_embedding_model": "text-embedding-3-small",
        "concurrency": 2,
        "temperature": 0.0,
    }
    return RunMetadata.model_validate(payload | overrides)


def _gate(passed: bool = True) -> Gate:
    return Gate(
        passed=passed,
        items=[
            GateItem(name="pass_rate", value=1.0, threshold=0.85, passed=passed),
            GateItem(name="ragas_faithfulness", value=0.9, threshold=0.85, passed=True),
            GateItem(
                name="ragas_factual_correctness",
                value=0.4,
                threshold=0.8,
                passed=True,
                gating=False,
            ),
        ],
    )


def _run(*, passed: bool = True, answer: str = "18% [1].") -> RunResult:
    checks = [
        CheckResult(name="behavior", passed=passed),
        CheckResult(name="facts", passed=passed, detail="missing facts: rate"),
    ]
    responding = CaseResult(
        case_id="vat-standard-rate",
        category="rate",
        steps=[
            make_step_result(
                response=make_response(answer=answer),
                checks=checks,
                failure_modes=[] if passed else ["fact_failure:rate"],
            )
        ],
        ragas=RagasScores(faithfulness=0.9, context_recall=0.8),
    )
    refusal = CaseResult(
        case_id="offtopic-weather",
        category="refusal",
        steps=[
            make_step_result(
                case_id="offtopic-weather",
                category="refusal",
                response=make_response(
                    answer="Out of scope.", refused=True, reason="off_topic", citations=[]
                ),
                checks=[CheckResult(name="behavior", passed=True)],
            )
        ],
    )
    return RunResult(
        metadata=_metadata(),
        cases=[responding, refusal],
        metrics=Metrics(total_cases=2, total_steps=2, pass_rate=0.5),
        gate=_gate(passed),
        baseline_comparison=BaselineComparison(),
        ragas_experiment_name="lankatax-golden-1.0.0-abc1234",
        ragas_experiment_path="eval/ragas/experiments/lankatax-golden-1.0.0-abc1234.csv",
    )


def test_write_report_creates_the_three_artefacts(tmp_path: Path) -> None:
    directory = write_report(_run(), output_dir=tmp_path, label="unit")

    assert directory.parent == tmp_path
    assert directory.name.endswith("-unit")
    assert (directory / "report.json").exists()
    assert (directory / "report.md").exists()
    assert (directory / "responses.jsonl").exists()


def test_a_label_cannot_escape_the_output_directory(tmp_path: Path) -> None:
    directory = write_report(_run(), output_dir=tmp_path, label="../../escaped")

    assert directory.parent == tmp_path
    assert ".." not in directory.parts
    assert list(tmp_path.iterdir()) == [directory]


def test_a_label_is_reduced_to_one_directory_name(tmp_path: Path) -> None:
    directory = write_report(_run(), output_dir=tmp_path, label="a/b c:run")

    assert directory.name.endswith("-a-b-c-run")
    assert directory.is_dir()


def test_report_json_keeps_metadata_cases_and_gates(tmp_path: Path) -> None:
    directory = write_report(_run(), output_dir=tmp_path, label="unit")

    body = json.loads((directory / "report.json").read_text(encoding="utf-8"))

    assert body["metadata"]["dataset_sha256"] == SHA
    assert body["metadata"]["ragas_enabled"] is True
    assert body["metrics"]["total_cases"] == 2
    assert body["gate"]["passed"] is True
    assert len(body["cases"]) == 2
    assert body["cases"][0]["steps"][0]["checks"][0]["name"] == "behavior"
    assert body["cases"][0]["ragas"]["faithfulness"] == 0.9
    assert body["ragas_experiment_name"] == "lankatax-golden-1.0.0-abc1234"


def test_report_markdown_covers_every_section(tmp_path: Path) -> None:
    directory = write_report(_run(passed=False, answer="It depends " * 100), output_dir=tmp_path)

    markdown = (directory / "report.md").read_text(encoding="utf-8")

    assert "# LankaTax golden-set report — FAIL" in markdown
    assert "http://localhost:8000" in markdown
    assert SHA in markdown
    assert "## Deterministic checks" in markdown
    assert "## RAGAS metrics" in markdown
    assert "ragas_faithfulness" in markdown
    assert "| ragas_factual_correctness | 0.400 | >= 0.800 | info |" in markdown
    assert "## Categories" in markdown
    assert "## Failure modes" in markdown
    assert "fact_failure:rate" in markdown
    assert "## Failing steps" in markdown
    assert "vat-standard-rate" in markdown
    assert "It depends" in markdown
    assert "…" in markdown
    assert "eval/ragas/experiments/lankatax-golden-1.0.0-abc1234.csv" in markdown


def test_report_lists_retrieval_misses_separately(tmp_path: Path) -> None:
    from tests.eval_helpers import make_step_result

    run = _run()
    run.cases[0].steps[0] = make_step_result(
        response=make_response(answer="It depends [1]."),
        checks=[
            CheckResult(name="facts_in_context", passed=False, detail="never retrieved: rate"),
            CheckResult(name="facts", passed=False, detail="missing facts: rate"),
        ],
        failure_modes=["context_miss:rate", "fact_failure:rate"],
    )
    directory = write_report(run, output_dir=tmp_path)

    markdown = (directory / "report.md").read_text(encoding="utf-8")

    assert "## Retrieval misses" in markdown
    assert "| vat-standard-rate | rate |" in markdown


def test_report_markdown_lists_ragas_scores_per_case(tmp_path: Path) -> None:
    directory = write_report(_run(), output_dir=tmp_path)

    markdown = (directory / "report.md").read_text(encoding="utf-8")

    assert "## RAGAS scores per case" in markdown
    assert "| vat-standard-rate | 0.900 |" in markdown


def test_responses_jsonl_has_one_line_per_case(tmp_path: Path) -> None:
    directory = write_report(_run(), output_dir=tmp_path)

    lines = (directory / "responses.jsonl").read_text(encoding="utf-8").splitlines()

    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["case_id"] == "vat-standard-rate"
    assert first["passed"] is True
    assert first["steps"][0]["answer"] == "18% [1]."
    assert first["ragas"]["faithfulness"] == 0.9
    assert json.loads(lines[1])["steps"][0]["refused"] is True


def test_reports_never_contain_secrets(tmp_path: Path) -> None:
    directory = write_report(_run(), output_dir=tmp_path)
    text = "".join(
        (directory / name).read_text(encoding="utf-8")
        for name in ("report.json", "report.md", "responses.jsonl")
    )

    assert "sk-" not in text
    assert "authorization" not in text.casefold()
    assert "openai_api_key" not in text.casefold()
