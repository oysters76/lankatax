"""CLI tests for ``lankatax eval``: validate, list and the run wiring."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from lankatax_ai.backend.config import settings
from lankatax_ai.cli.main import app
from lankatax_ai.eval.types import RunResult

pytestmark = pytest.mark.unit

RUNNER = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(output: str) -> str:
    """Strip Rich colour codes and collapse whitespace.

    CI's terminal makes Rich emit ANSI spans *inside* the help text, so any
    substring assertion must run on the plain text.
    """
    return " ".join(_ANSI_RE.sub("", output).split())


def _require_ragas() -> None:
    pytest.importorskip("ragas")


def _passing_run() -> RunResult:
    from tests.test_eval_report import _run

    return _run()


def test_validate_accepts_the_shipped_dataset() -> None:
    result = RUNNER.invoke(app, ["eval", "validate"])

    assert result.exit_code == 0
    assert "43 cases, 44 steps" in result.output
    assert "sha256" in result.output
    assert result.output.rstrip().endswith("OK")


def test_validate_reports_a_missing_dataset(tmp_path: Path) -> None:
    result = RUNNER.invoke(app, ["eval", "validate", "--dataset", str(tmp_path / "none.yaml")])

    assert result.exit_code == 1
    assert "cannot read dataset" in result.output


def test_list_prints_every_case_and_can_filter() -> None:
    everything = RUNNER.invoke(app, ["eval", "list"])
    refusals = RUNNER.invoke(app, ["eval", "list", "--category", "refusal"])

    assert everything.exit_code == 0
    assert "43 cases" in everything.output
    assert "vat-standard-rate" in everything.output
    assert refusals.exit_code == 0
    assert "8 cases" in refusals.output
    assert "offtopic-weather" in refusals.output


def test_run_help_works_without_the_eval_group() -> None:
    # Pin the width: Rich wraps the option column to the terminal, which is
    # narrow on CI and splits e.g. "--no-ragas" across lines.
    result = RUNNER.invoke(app, ["eval", "run", "--help"], env={"COLUMNS": "120"})

    assert result.exit_code == 0
    rendered = _plain(result.output)
    assert "Usage: lankatax eval run" in rendered
    # Rich renders the pair as "--ragas --no-ragas", Click as "--ragas / --no-ragas".
    assert "--no-ragas" in rendered


def test_the_eval_sub_app_registers_its_commands() -> None:
    from lankatax_ai.cli.eval import eval_app

    assert {command.name for command in eval_app.registered_commands} == {
        "validate",
        "list",
        "run",
    }


def test_run_requires_a_key_when_ragas_is_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_ragas()
    monkeypatch.setattr(settings, "openai_api_key", SecretStr(""))

    result = RUNNER.invoke(app, ["eval", "run", "--ragas"])

    assert result.exit_code == 2
    assert "OPENAI_API_KEY" in result.output


def test_run_without_ragas_works_without_a_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _require_ragas()
    monkeypatch.setattr(settings, "openai_api_key", SecretStr(""))
    _patch_run(monkeypatch, _passing_run())

    result = RUNNER.invoke(
        app,
        ["eval", "run", "--no-ragas", "--output-dir", str(tmp_path), "--label", "unit"],
    )

    assert result.exit_code == 0, result.output
    assert "PASS" in result.output
    reports = list(tmp_path.glob("*-unit/report.md"))
    assert reports, result.output


def test_run_exits_one_when_a_gate_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _require_ragas()
    from tests.test_eval_report import _run

    _patch_run(monkeypatch, _run(passed=False))

    result = RUNNER.invoke(
        app,
        ["eval", "run", "--no-ragas", "--output-dir", str(tmp_path), "--label", "fail"],
    )

    assert result.exit_code == 1
    assert "gate failed: pass_rate" in result.output
    assert "FAIL" in result.output


def test_run_writes_the_baseline_only_on_a_passing_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _require_ragas()
    from tests.test_eval_report import _run

    target = tmp_path / "baseline.json"
    _patch_run(monkeypatch, _run(passed=False))

    failed = RUNNER.invoke(
        app,
        [
            "eval",
            "run",
            "--no-ragas",
            "--output-dir",
            str(tmp_path),
            "--write-baseline",
            str(target),
        ],
    )

    assert failed.exit_code == 1
    assert not target.exists()

    _patch_run(monkeypatch, _run())
    passed = RUNNER.invoke(
        app,
        [
            "eval",
            "run",
            "--no-ragas",
            "--output-dir",
            str(tmp_path),
            "--write-baseline",
            str(target),
        ],
    )

    assert passed.exit_code == 0, passed.output
    assert target.exists()
    assert "dataset_sha256" in target.read_text(encoding="utf-8")


def test_run_rejects_an_unreadable_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _require_ragas()
    baseline = tmp_path / "broken.json"
    baseline.write_text("{not json", encoding="utf-8")

    result = RUNNER.invoke(app, ["eval", "run", "--no-ragas", "--baseline", str(baseline)])

    assert result.exit_code == 2
    assert "not a valid baseline" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["--max-drop", "-1"],
        ["--max-drop", "2"],
        ["--concurrency", "0"],
        ["--concurrency", "99"],
        ["--timeout", "0"],
        ["--max-retries", "-1"],
    ],
)
def test_run_rejects_out_of_range_options(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    _require_ragas()
    _patch_run(monkeypatch, _passing_run())

    result = RUNNER.invoke(app, ["eval", "run", "--no-ragas", *args])

    assert result.exit_code == 2, result.output
    assert "Invalid value" in result.output


def test_run_reports_an_unwritable_report_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_ragas()
    _patch_run(monkeypatch, _passing_run())

    def boom(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("read-only file system")

    monkeypatch.setattr("lankatax_ai.cli.eval.write_report", boom)

    result = RUNNER.invoke(app, ["eval", "run", "--no-ragas"])

    assert result.exit_code == 2
    assert "cannot write the report" in result.output
    assert "Traceback" not in result.output


def test_judge_timeout_is_separate_from_the_request_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_ragas()
    seen: dict[str, Any] = {}

    class _FakeScorers:
        def __init__(self, **kwargs: Any) -> None:
            seen["scorer"] = kwargs

    async def fake_run(dataset: Any, **kwargs: Any) -> RunResult:
        seen["run"] = kwargs
        return _passing_run()

    monkeypatch.setattr("lankatax_ai.eval.ragas_metrics.RagasScorers", _FakeScorers)
    monkeypatch.setattr("lankatax_ai.cli.eval.run_evaluation", fake_run)

    result = RUNNER.invoke(
        app,
        ["eval", "run", "--timeout", "3", "--ragas-timeout", "7", "--max-retries", "1"],
    )

    assert result.exit_code == 0, result.output
    assert seen["scorer"]["timeout"] == 7
    assert seen["scorer"]["max_retries"] == 1
    assert seen["run"]["timeout"] == 3


def test_run_prints_the_distinct_ragas_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_ragas()
    run = _passing_run()
    run.cases[0].ragas = (
        run.cases[0].ragas
        or __import__("lankatax_ai.eval.types", fromlist=["RagasScores"]).RagasScores()
    )
    run.cases[0].ragas.errors = ["factual_correctness: model definitely-not-a-model not found"]
    _patch_run(monkeypatch, run)

    result = RUNNER.invoke(app, ["eval", "run", "--no-ragas"])

    assert (
        "ragas error: factual_correctness: model definitely-not-a-model not found" in result.output
    )


def _patch_run(monkeypatch: pytest.MonkeyPatch, result: RunResult) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def fake_run(dataset: Any, **kwargs: Any) -> RunResult:
        calls.append(kwargs)
        return result

    monkeypatch.setattr("lankatax_ai.cli.eval.run_evaluation", fake_run)
    return calls
