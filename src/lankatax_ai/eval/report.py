"""Write the JSON, Markdown and JSONL artefacts of one evaluation run."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lankatax_ai.eval.types import (
    BaselineComparison,
    CaseResult,
    GateItem,
    RunResult,
    StepResult,
)

__all__ = ["write_report"]

_ANSWER_PREVIEW_CHARS = 600
_UNSAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9._-]+")
_RAGAS_FIELDS = (
    "faithfulness",
    "answer_relevancy",
    "factual_correctness",
    "context_precision",
    "context_recall",
)


def write_report(run: RunResult, *, output_dir: Path, label: str = "run") -> Path:
    """Write ``report.json``, ``report.md`` and ``responses.jsonl``; return the directory."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = _safe_label(label)
    directory = output_dir / f"{stamp}-{suffix}" if suffix else output_dir / stamp
    directory.mkdir(parents=True, exist_ok=True)

    (directory / "report.json").write_text(run.model_dump_json(indent=2), encoding="utf-8")
    (directory / "report.md").write_text(_markdown(run), encoding="utf-8")
    (directory / "responses.jsonl").write_text(_jsonl(run), encoding="utf-8")
    return directory


def _safe_label(label: str) -> str:
    """Turn a caller-supplied label into one directory name.

    Labels reach the CLI and therefore a user-controlled string; without this a
    label such as ``../../etc`` would write outside ``--output-dir``.
    """
    cleaned = _UNSAFE_LABEL_RE.sub("-", label).strip(".-")
    return cleaned.replace("..", "-")


def _jsonl(run: RunResult) -> str:
    lines = []
    for case in run.cases:
        payload = {
            "case_id": case.case_id,
            "category": case.category,
            "passed": case.passed,
            "steps": [_step_payload(step) for step in case.steps],
            "ragas": case.ragas.model_dump() if case.ragas is not None else None,
        }
        lines.append(json.dumps(payload, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


def _step_payload(step: StepResult) -> dict[str, Any]:
    response = step.response
    return {
        "step_index": step.step_index,
        "question": step.question,
        "answer": response.answer if response is not None else None,
        "refused": response.refused if response is not None else None,
        "reason": response.reason if response is not None else None,
        "citations": [citation.model_dump() for citation in response.citations]
        if response is not None
        else [],
        "evidence": [evidence.model_dump() for evidence in response.evidence]
        if response is not None
        else [],
        "checks": [check.model_dump() for check in step.checks],
        "failure_modes": step.failure_modes,
        "error": step.error,
    }


def _markdown(run: RunResult) -> str:
    meta = run.metadata
    status = "PASS" if run.passed else "FAIL"
    lines = [
        f"# LankaTax golden-set report — {status}",
        "",
        "| | |",
        "| --- | --- |",
        f"| Run | `{meta.run_id}` |",
        f"| Endpoint | `{meta.base_url}` |",
        f"| Git | `{meta.git_sha}` |",
        f"| Started | {meta.started_at.isoformat()} |",
        f"| Duration | {meta.duration_seconds:.1f}s |",
        f"| Dataset | {meta.dataset_name} v{meta.dataset_version} |",
        f"| Dataset sha256 | `{meta.dataset_sha256}` |",
        f"| Corpus snapshot | {meta.source_snapshot.isoformat()} |",
        (
            f"| RAGAS | {'enabled' if meta.ragas_enabled else 'disabled'} "
            f"({meta.ragas_model} / {meta.ragas_embedding_model}) |"
        ),
        f"| Concurrency / temperature | {meta.concurrency} / {meta.temperature} |",
        f"| Cases / steps | {run.metrics.total_cases} / {run.metrics.total_steps} |",
        "",
    ]

    if run.ragas_experiment_name:
        lines.extend(
            [
                (
                    f"RAGAS experiment: `{run.ragas_experiment_name}` "
                    f"(`{run.ragas_experiment_path}`)"
                ),
                "",
            ]
        )

    deterministic = [item for item in run.gate.items if not item.name.startswith("ragas_")]
    ragas_items = [item for item in run.gate.items if item.name.startswith("ragas_")]

    lines.extend(["## Deterministic checks", ""])
    lines.extend(_metrics_table(deterministic))
    lines.extend(["", "## RAGAS metrics", ""])
    if ragas_items:
        lines.extend(_metrics_table(ragas_items))
    else:
        lines.append("RAGAS was disabled for this run (`--no-ragas`); its gates are skipped.")
    lines.extend(["", "## Categories", "", "| Category | Cases | Passed | Pass rate |"])
    lines.append("| --- | ---: | ---: | ---: |")
    for name, category in run.metrics.categories.items():
        lines.append(
            f"| {name} | {category.total_cases} | {category.passed_cases} | "
            f"{_fmt(category.pass_rate)} |"
        )

    lines.extend(["", "## Failure modes", ""])
    if run.metrics.failure_modes:
        lines.extend(["| Failure mode | Count |", "| --- | ---: |"])
        for mode, count in run.metrics.failure_modes.items():
            lines.append(f"| `{mode}` | {count} |")
    else:
        lines.append("None.")

    lines.extend(["", "## Failing steps", ""])
    failing = [(case, step) for case in run.cases for step in case.steps if not step.passed]
    if not failing:
        lines.append("None.")
    for case, step in failing:
        lines.extend(_failing_step(case, step))

    lines.extend(_retrieval_misses(run))
    lines.extend(_ragas_section(run))
    lines.extend(["", "## Baseline", "", _baseline(run.baseline_comparison), ""])
    return "\n".join(lines)


def _metrics_table(items: list[GateItem]) -> list[str]:
    if not items:
        return ["No gates in this section."]
    lines = ["| Metric | Value | Gate | Status |", "| --- | ---: | ---: | --- |"]
    for item in items:
        comparator = ">=" if item.higher_is_better else "<="
        status = "info" if not item.gating else ("PASS" if item.passed else "**FAIL**")
        lines.append(
            f"| {item.name} | {_fmt(item.value)} | {comparator} {_fmt(item.threshold)} | {status} |"
        )
    return lines


def _failing_step(case: CaseResult, step: StepResult) -> list[str]:
    answer = step.response.answer if step.response is not None else ""
    truncated = answer[:_ANSWER_PREVIEW_CHARS]
    if len(answer) > _ANSWER_PREVIEW_CHARS:
        truncated += "…"
    failed = [check.name for check in step.checks if not check.passed and check.gating]
    return [
        "",
        f"### {case.case_id} — step {step.step_index + 1}",
        "",
        f"- Question: {step.question}",
        (
            f"- Expected: {step.expected.behavior.value}; facts "
            f"{[fact.name for fact in step.expected.facts]}; "
            f"reasons {step.expected.reasons}"
        ),
        f"- Failed checks: {failed or step.failure_modes}",
        f"- Failure modes: {step.failure_modes}",
        f"- Error: {step.error}" if step.error else "- Error: none",
        "",
        "```text",
        truncated or "<no answer>",
        "```",
    ]


def _retrieval_misses(run: RunResult) -> list[str]:
    """Cases whose expected facts never reached the model.

    Kept apart from failing steps: these are retrieval defects, so a prompt change
    cannot fix them.
    """
    misses = [
        (case.case_id, check.detail)
        for case in run.cases
        for step in case.steps
        for check in step.checks
        if check.name == "facts_in_context" and not check.passed
    ]
    lines = ["", "## Retrieval misses", ""]
    if not misses:
        lines.append("None: every expected fact reached the model.")
        return lines
    lines.extend(["| Case | Missing facts |", "| --- | --- |"])
    for case_id, detail in misses:
        lines.append(f"| {case_id} | {detail.removeprefix('never retrieved: ')} |")
    return lines


def _ragas_section(run: RunResult) -> list[str]:
    scored = [case for case in run.cases if case.ragas is not None]
    if not scored:
        return []
    lines = [
        "",
        "## RAGAS scores per case",
        "",
        (
            "| Case | Faithfulness | Answer relevancy | Factual correctness | "
            "Context precision | Context recall | Errors |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for case in scored:
        assert case.ragas is not None
        values = " | ".join(_fmt(getattr(case.ragas, field)) for field in _RAGAS_FIELDS)
        errors = "; ".join(case.ragas.errors) or ""
        lines.append(f"| {case.case_id} | {values} | {errors} |")
    return lines


def _baseline(comparison: BaselineComparison) -> str:
    if comparison.skipped:
        return f"Skipped: {comparison.reason}"
    if not comparison.items:
        return "No comparable metrics in the baseline."
    lines = [
        "| Metric | Current | Baseline | Floor | Status |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for item in comparison.items:
        status = "PASS" if item.passed else "**FAIL**"
        lines.append(
            f"| {item.name} | {_fmt(item.current)} | {_fmt(item.baseline)} "
            f"| {_fmt(item.allowed_floor)} | {status} |"
        )
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"
