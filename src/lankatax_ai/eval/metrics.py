"""Aggregate case results into metrics, evaluate gates, compare to a baseline."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from statistics import mean

from lankatax_ai.backend.config import settings
from lankatax_ai.eval.types import (
    Baseline,
    BaselineComparison,
    BaselineItem,
    Behavior,
    CaseResult,
    CategoryMetrics,
    Gate,
    GateItem,
    Metrics,
    StepResult,
)

__all__ = [
    "build_gate",
    "compare_to_baseline",
    "compute_metrics",
    "make_baseline",
]

_RATE_FIELDS = (
    "pass_rate",
    "behavior_accuracy",
    "refusal_accuracy",
    "citation_validity",
    "source_hit_rate",
    "fact_in_context",
    "fact_in_answer",
    "ragas_faithfulness_mean",
    "ragas_answer_relevancy_mean",
    "ragas_factual_correctness_mean",
    "ragas_context_precision_mean",
    "ragas_context_recall_mean",
)


def compute_metrics(cases: list[CaseResult]) -> Metrics:
    """Every reported number, derived from the graded cases only."""
    steps = [step for case in cases for step in case.steps]
    refused = [step for step in steps if step.expected.behavior is Behavior.REFUSE]
    answered = [step for step in steps if step.expected.behavior is Behavior.ANSWER]

    latencies = [step.response.latency_ms for step in steps if step.response is not None]
    llm_calls = sum(step.response.usage.llm_calls for step in steps if step.response is not None)

    attempted = [case for case in cases if case.ragas is not None]
    failures: dict[str, int] = {}
    for step in steps:
        for mode in step.failure_modes:
            failures[mode] = failures.get(mode, 0) + 1

    metrics = Metrics(
        total_cases=len(cases),
        total_steps=len(steps),
        answered_steps=len(answered),
        refused_steps=len(refused),
        pass_rate=_rate(sum(1 for step in steps if step.passed), len(steps)),
        behavior_accuracy=_rate(_checks_passed(steps, "behavior"), len(steps)),
        refusal_accuracy=_rate(
            sum(
                1
                for step in refused
                if _check_passed(step, "behavior") and _check_passed(step, "reason")
            ),
            len(refused),
        ),
        citation_validity=_rate(
            _checks_passed(_citation_steps(steps), "citations"),
            len(_citation_steps(steps)),
        ),
        source_hit_rate=_rate(
            _checks_passed([step for step in steps if _has(step, "sources")], "sources"),
            sum(1 for step in steps if _has(step, "sources")),
        ),
        fact_in_context=_rate(
            _checks_passed(
                [step for step in steps if _has(step, "facts_in_context")], "facts_in_context"
            ),
            sum(1 for step in steps if _has(step, "facts_in_context")),
        ),
        fact_in_answer=_rate(
            _checks_passed([step for step in steps if _has(step, "facts")], "facts"),
            sum(1 for step in steps if _has(step, "facts")),
        ),
        forbidden_violations=sum(1 for step in steps if _has_failed(step, "forbidden")),
        ragas_scored_cases=len(attempted),
        ragas_faithfulness_mean=_ragas_mean(attempted, "faithfulness"),
        ragas_answer_relevancy_mean=_ragas_mean(attempted, "answer_relevancy"),
        ragas_factual_correctness_mean=_ragas_mean(attempted, "factual_correctness"),
        ragas_context_precision_mean=_ragas_mean(attempted, "context_precision"),
        ragas_context_recall_mean=_ragas_mean(attempted, "context_recall"),
        ragas_error_rate=_rate(
            sum(1 for case in attempted if case.ragas and case.ragas.errors), len(attempted)
        ),
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        total_llm_calls=llm_calls,
        avg_llm_calls=_round(llm_calls / len(steps)) if steps else None,
        failure_modes=dict(sorted(failures.items())),
        categories=_categories(cases),
    )
    return metrics


def build_gate(metrics: Metrics, *, ragas_enabled: bool) -> Gate:
    """Compare the run against the configured thresholds."""
    items = [
        _higher("pass_rate", metrics.pass_rate, settings.eval_min_pass_rate),
        _higher(
            "behavior_accuracy", metrics.behavior_accuracy, settings.eval_min_behavior_accuracy
        ),
        _higher("refusal_accuracy", metrics.refusal_accuracy, settings.eval_min_refusal_accuracy),
        _higher(
            "citation_validity", metrics.citation_validity, settings.eval_min_citation_validity
        ),
        _higher("source_hit_rate", metrics.source_hit_rate, settings.eval_min_source_hit_rate),
        _higher("fact_in_context", metrics.fact_in_context, settings.eval_min_fact_in_context),
        _higher("fact_in_answer", metrics.fact_in_answer, settings.eval_min_fact_in_answer),
        _lower("p95_latency_ms", metrics.p95_latency_ms, settings.eval_max_p95_latency_ms),
    ]
    if ragas_enabled:
        items.extend(
            [
                _higher(
                    "ragas_faithfulness",
                    metrics.ragas_faithfulness_mean,
                    settings.eval_min_ragas_faithfulness,
                    required=True,
                ),
                _higher(
                    "ragas_answer_relevancy",
                    metrics.ragas_answer_relevancy_mean,
                    settings.eval_min_ragas_answer_relevancy,
                    required=True,
                ),
                # Reported, never gated: RAGAS factual-correctness decomposes
                # one-sentence references into one claim and the judge scores a
                # faithful paraphrase 0.0 (measured), so a threshold here fails
                # correct answers. See docs/eval.md.
                _higher(
                    "ragas_factual_correctness",
                    metrics.ragas_factual_correctness_mean,
                    settings.eval_min_ragas_factual_correctness,
                    required=False,
                    gating=False,
                ),
                _higher(
                    "ragas_context_precision",
                    metrics.ragas_context_precision_mean,
                    settings.eval_min_ragas_context_precision,
                    required=True,
                ),
                _higher(
                    "ragas_context_recall",
                    metrics.ragas_context_recall_mean,
                    settings.eval_min_ragas_context_recall,
                    required=True,
                ),
                _lower(
                    "ragas_error_rate", metrics.ragas_error_rate, settings.eval_max_ragas_error_rate
                ),
            ]
        )
    return Gate(passed=all(item.passed for item in items), items=items)


def make_baseline(metrics: Metrics, *, dataset_sha256: str, dataset_version: str) -> Baseline:
    """Wrap one passing run's metrics as the new baseline."""
    return Baseline(
        dataset_sha256=dataset_sha256,
        dataset_version=dataset_version,
        created_at=datetime.now(UTC),
        metrics=metrics,
    )


def compare_to_baseline(
    current: Metrics,
    baseline: Baseline,
    *,
    dataset_sha256: str,
    max_drop: float = 0.05,
) -> BaselineComparison:
    """Fail a metric when it drops more than ``max_drop`` below the baseline."""
    if current.pass_rate is None:
        return BaselineComparison(skipped=True, reason="current run has no steps")

    if baseline.dataset_sha256 != dataset_sha256:
        return BaselineComparison(
            skipped=True,
            reason=(
                "dataset hash differs from the baseline "
                f"({dataset_sha256[:12]} != {baseline.dataset_sha256[:12]})"
            ),
        )

    items: list[BaselineItem] = []
    for name in _RATE_FIELDS:
        now = getattr(current, name)
        before = getattr(baseline.metrics, name)
        if now is None or before is None:
            continue
        floor = before - max_drop
        items.append(
            BaselineItem(
                name=name,
                current=now,
                baseline=before,
                allowed_floor=_round(floor),
                passed=now >= floor,
            )
        )
    return BaselineComparison(passed=all(item.passed for item in items), items=items)


def _higher(
    name: str,
    value: float | None,
    threshold: float,
    *,
    required: bool = False,
    gating: bool = True,
) -> GateItem:
    if value is None:
        return GateItem(
            name=name,
            value=None,
            threshold=threshold,
            higher_is_better=True,
            passed=not required or not gating,
            gating=gating,
        )
    return GateItem(
        name=name,
        value=_round(value),
        threshold=threshold,
        higher_is_better=True,
        passed=value >= threshold if gating else True,
        gating=gating,
    )


def _lower(name: str, value: float | None, threshold: float) -> GateItem:
    if value is None:
        return GateItem(name=name, value=None, threshold=threshold, higher_is_better=False)
    return GateItem(
        name=name,
        value=_round(value),
        threshold=threshold,
        higher_is_better=False,
        passed=value <= threshold,
    )


def _categories(cases: list[CaseResult]) -> dict[str, CategoryMetrics]:
    categories: dict[str, CategoryMetrics] = {}
    for case in cases:
        entry = categories.setdefault(case.category, CategoryMetrics())
        entry.total_cases += 1
        if case.passed:
            entry.passed_cases += 1
    for entry in categories.values():
        entry.pass_rate = _rate(entry.passed_cases, entry.total_cases)
    return dict(sorted(categories.items()))


def _citation_steps(steps: list[StepResult]) -> list[StepResult]:
    """Steps whose citations are asserted: answers that need them, and refusals.

    A refusal must carry no citations, so leaving refusals out would let an
    answer bot that refuses *and cites* pass the citation gate.
    """
    return [
        step
        for step in steps
        if step.expected.behavior is Behavior.REFUSE or step.expected.citations.required
    ]


def _checks_passed(steps: list[StepResult], name: str) -> int:
    return sum(1 for step in steps if _check_passed(step, name))


def _check_passed(step: StepResult, name: str) -> bool:
    return any(check.name == name and check.passed for check in step.checks)


def _has(step: StepResult, name: str) -> bool:
    return any(check.name == name for check in step.checks)


def _has_failed(step: StepResult, name: str) -> bool:
    return any(check.name == name and not check.passed for check in step.checks)


def _ragas_mean(cases: list[CaseResult], field: str) -> float | None:
    values = [
        value
        for case in cases
        if case.ragas is not None
        for value in [getattr(case.ragas, field)]
        if value is not None and math.isfinite(value)
    ]
    if not values:
        return None
    return _round(mean(values))


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return _round(numerator / denominator)


def _percentile(values: list[int], quantile: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _round(value: float) -> float:
    return round(value, 4)
