"""Metrics, gate and baseline tests."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from lankatax_ai.backend.config import settings
from lankatax_ai.eval.metrics import (
    build_gate,
    compare_to_baseline,
    compute_metrics,
    make_baseline,
)
from lankatax_ai.eval.types import (
    Behavior,
    CaseResult,
    CheckResult,
    Expectation,
    Metrics,
    RagasScores,
)
from tests.eval_helpers import make_response, make_step_result

pytestmark = pytest.mark.unit

ALL_CHECKS = (
    "behavior",
    "reason",
    "citations",
    "sources",
    "facts_in_context",
    "facts",
    "forbidden",
)


def _answered(*, passed: bool = True, latency_ms: int = 100, llm_calls: int = 1) -> object:
    return make_step_result(
        response=make_response(latency_ms=latency_ms, llm_calls=llm_calls),
        checks=[CheckResult(name=name, passed=passed) for name in ALL_CHECKS],
    )


def _refusal(*, passed: bool = True) -> object:
    expect = Expectation(behavior=Behavior.REFUSE, reasons=["off_topic"])
    return make_step_result(
        expect=expect,
        response=make_response(
            answer="Out of scope.",
            refused=True,
            reason="off_topic",
            citations=[],
        ),
        checks=[
            CheckResult(name="behavior", passed=passed),
            CheckResult(name="reason", passed=passed),
            CheckResult(name="citations", passed=passed),
        ],
    )


def _case(case_id: str, *steps: object, category: str = "rate", ragas: RagasScores | None = None):
    return CaseResult(case_id=case_id, category=category, steps=list(steps), ragas=ragas)


def test_an_empty_run_reports_no_rates() -> None:
    metrics = compute_metrics([])

    assert metrics.total_cases == 0
    assert metrics.total_steps == 0
    assert metrics.pass_rate is None
    assert metrics.behavior_accuracy is None
    assert metrics.refusal_accuracy is None
    assert metrics.p95_latency_ms is None
    assert metrics.ragas_error_rate is None


def test_rates_use_their_own_denominators() -> None:
    metrics = compute_metrics(
        [
            _case("a", _answered(), _answered()),
            _case("b", _answered(passed=False), category="threshold"),
        ]
    )

    assert metrics.total_cases == 2
    assert metrics.total_steps == 3
    assert metrics.pass_rate == pytest.approx(0.6667, abs=1e-4)
    assert metrics.behavior_accuracy == pytest.approx(0.6667, abs=1e-4)
    assert metrics.citation_validity == pytest.approx(0.6667, abs=1e-4)
    assert metrics.fact_in_context == pytest.approx(0.6667, abs=1e-4)
    assert metrics.fact_in_answer == pytest.approx(0.6667, abs=1e-4)
    assert metrics.source_hit_rate == pytest.approx(0.6667, abs=1e-4)
    assert metrics.refusal_accuracy is None


def test_refusal_accuracy_counts_only_refusal_steps() -> None:
    metrics = compute_metrics(
        [
            _case("a", _refusal(), category="refusal"),
            _case("b", _refusal(passed=False), category="refusal"),
            _case("c", _answered()),
        ]
    )

    assert metrics.refused_steps == 2
    assert metrics.answered_steps == 1
    assert metrics.refusal_accuracy == 0.5


def test_a_refusal_that_cites_fails_citation_validity() -> None:
    citing_refusal = make_step_result(
        expect=Expectation(behavior=Behavior.REFUSE, reasons=["off_topic"]),
        response=make_response(
            answer="Out of scope.", refused=True, reason="off_topic", citations=[]
        ),
        checks=[
            CheckResult(name="behavior", passed=True),
            CheckResult(name="citations", passed=False, detail="1 citations on a refusal"),
        ],
    )

    metrics = compute_metrics([_case("a", _answered(), citing_refusal)])

    assert metrics.citation_validity == 0.5


def test_forbidden_violations_and_failure_modes_are_counted() -> None:
    step = make_step_result(
        response=make_response(),
        checks=[
            CheckResult(name="behavior", passed=True),
            CheckResult(name="forbidden", passed=False),
        ],
        failure_modes=["forbidden_text"],
    )

    metrics = compute_metrics([_case("a", step)])

    assert metrics.forbidden_violations == 1
    assert metrics.failure_modes == {"forbidden_text": 1}


def test_latency_and_llm_calls_are_aggregated() -> None:
    steps = [_answered(latency_ms=value, llm_calls=2) for value in (100, 200, 300, 400)]

    metrics = compute_metrics([_case("a", *steps)])

    assert metrics.p50_latency_ms == 200
    assert metrics.p95_latency_ms == 400
    assert metrics.total_llm_calls == 8
    assert metrics.avg_llm_calls == 2


def test_categories_report_their_pass_rate() -> None:
    metrics = compute_metrics(
        [
            _case("a", _answered(), category="rate"),
            _case("b", _answered(passed=False), category="rate"),
            _case("c", _refusal(), category="refusal"),
        ]
    )

    assert metrics.categories["rate"].total_cases == 2
    assert metrics.categories["rate"].passed_cases == 1
    assert metrics.categories["rate"].pass_rate == 0.5
    assert metrics.categories["refusal"].pass_rate == 1.0


def test_ragas_means_and_error_rate() -> None:
    metrics = compute_metrics(
        [
            _case("a", _answered(), ragas=RagasScores(faithfulness=0.9, context_recall=0.8)),
            _case(
                "b", _answered(), ragas=RagasScores(faithfulness=0.7, errors=["context_recall: x"])
            ),
            _case("c", _answered()),
        ]
    )

    assert metrics.ragas_scored_cases == 2
    assert metrics.ragas_faithfulness_mean == 0.8
    assert metrics.ragas_context_recall_mean == 0.8
    assert metrics.ragas_factual_correctness_mean is None
    assert metrics.ragas_error_rate == 0.5


def test_gate_reports_every_threshold_and_fails_below_it(monkeypatch: pytest.MonkeyPatch) -> None:
    metrics = compute_metrics([_case("a", _answered(passed=False))])
    monkeypatch.setattr(settings, "eval_min_pass_rate", 0.99)

    gate = build_gate(metrics, ragas_enabled=False)

    pass_rate = next(item for item in gate.items if item.name == "pass_rate")
    assert pass_rate.passed is False
    assert "ragas_faithfulness" not in {item.name for item in gate.items}
    assert gate.passed is False


def test_gate_fails_when_ragas_metrics_are_expected_but_missing() -> None:
    metrics = compute_metrics([_case("a", _answered())])

    gate = build_gate(metrics, ragas_enabled=True)

    faithfulness = next(item for item in gate.items if item.name == "ragas_faithfulness")
    assert faithfulness.value is None
    assert faithfulness.passed is False
    assert gate.passed is False


def test_factual_correctness_is_reported_but_not_gated() -> None:
    scores = RagasScores(
        **{
            field: 0.95
            for field in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
        }
    )
    scores.factual_correctness = 0.1
    metrics = compute_metrics([_case("a", _answered(), ragas=scores)])

    gate = build_gate(metrics, ragas_enabled=True)

    factual = next(item for item in gate.items if item.name == "ragas_factual_correctness")
    assert factual.value == 0.1
    assert factual.gating is False
    assert factual.passed is True
    assert gate.passed is True


def test_a_passing_run_passes_the_gate() -> None:
    metrics = compute_metrics([_case("a", _answered(), ragas=RagasScores(**{f: 0.95 for f in ("faithfulness", "answer_relevancy", "factual_correctness", "context_precision", "context_recall")}))])  # fmt: skip

    gate = build_gate(metrics, ragas_enabled=True)

    assert gate.passed, [item for item in gate.items if not item.passed]


def test_baseline_comparison_detects_a_regression() -> None:
    baseline = Metrics.model_validate(
        {"pass_rate": 0.95, "behavior_accuracy": 1.0, "citation_validity": 1.0}
    )
    current = Metrics.model_validate(
        {"pass_rate": 0.80, "behavior_accuracy": 1.0, "citation_validity": 1.0}
    )
    stored = make_baseline(baseline, dataset_sha256="abc", dataset_version="1.0.0")

    comparison = compare_to_baseline(current, stored, dataset_sha256="abc", max_drop=0.05)

    assert comparison.skipped is False
    assert comparison.passed is False
    assert [item.name for item in comparison.items] == [
        "pass_rate",
        "behavior_accuracy",
        "citation_validity",
    ]
    assert comparison.items[0].allowed_floor == 0.9


def test_baseline_comparison_allows_a_small_drop() -> None:
    baseline = Metrics.model_validate({"pass_rate": 0.95})
    current = Metrics.model_validate({"pass_rate": 0.91})
    stored = make_baseline(baseline, dataset_sha256="abc", dataset_version="1.0.0")

    comparison = compare_to_baseline(current, stored, dataset_sha256="abc")

    assert comparison.passed is True


def test_baseline_comparison_skips_a_different_dataset() -> None:
    stored = make_baseline(
        Metrics.model_validate({"pass_rate": 0.9}), dataset_sha256="abc", dataset_version="1.0.0"
    )

    comparison = compare_to_baseline(
        Metrics.model_validate({"pass_rate": 0.5}), stored, dataset_sha256="def"
    )

    assert comparison.skipped is True
    assert "dataset hash differs" in comparison.reason
    assert comparison.passed is True


def test_baseline_comparison_ignores_metrics_missing_on_either_side() -> None:
    stored = make_baseline(
        Metrics.model_validate({"pass_rate": 0.9}), dataset_sha256="abc", dataset_version="1.0.0"
    )

    comparison = compare_to_baseline(
        Metrics.model_validate({"pass_rate": 0.9}), stored, dataset_sha256="abc"
    )

    assert [item.name for item in comparison.items] == ["pass_rate"]


def test_make_baseline_records_the_dataset_identity() -> None:
    stored = make_baseline(Metrics(), dataset_sha256="a" * 64, dataset_version="1.0.0")

    assert stored.dataset_sha256 == "a" * 64
    assert stored.dataset_version == "1.0.0"
    assert isinstance(stored.created_at, datetime)
    assert stored.created_at.tzinfo is UTC


def test_a_step_without_the_retrieval_check_is_not_in_its_denominator() -> None:
    with_context = make_step_result(
        checks=[
            CheckResult(name="facts_in_context", passed=True),
            CheckResult(name="facts", passed=True),
        ]
    )
    without_context = make_step_result(checks=[CheckResult(name="facts", passed=True)])

    metrics = compute_metrics([_case("a", with_context, without_context)])

    assert metrics.fact_in_context == 1.0
    assert metrics.fact_in_answer == 1.0
