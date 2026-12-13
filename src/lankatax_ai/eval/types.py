"""Dataset, response, result and metric models for the golden-set evaluation.

Everything here is plain Pydantic so a run round-trips through CSV and JSON
without a bespoke serializer.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "AskCitation",
    "AskEvidence",
    "AskResult",
    "AskUsage",
    "Baseline",
    "BaselineComparison",
    "BaselineItem",
    "Behavior",
    "CaseResult",
    "CategoryMetrics",
    "CheckResult",
    "CitationRule",
    "Dataset",
    "Expectation",
    "Fact",
    "FollowUpRule",
    "Gate",
    "GateItem",
    "GoldenCase",
    "Metrics",
    "Provenance",
    "RagasScores",
    "RunMetadata",
    "RunResult",
    "SourceRule",
    "Step",
    "StepResult",
    "TitleRule",
]

Category = Literal[
    "rate",
    "threshold",
    "deadline",
    "procedure",
    "refusal",
    "meta",
    "multilingual",
    "pii",
    "multi_turn",
]


class Behavior(StrEnum):
    """Whether a step should be answered or refused."""

    ANSWER = "answer"
    REFUSE = "refuse"


class Fact(BaseModel):
    """One claim an answer must contain, as alternatives or a regex."""

    model_config = ConfigDict(extra="forbid")

    name: str
    any_of: list[str] = Field(default_factory=list)
    regex: str | None = None


class SourceRule(BaseModel):
    """One expected source, matched against ``title + url`` of a citation."""

    model_config = ConfigDict(extra="forbid")

    any_of: list[str]


class CitationRule(BaseModel):
    """How many citations an answer must carry."""

    model_config = ConfigDict(extra="forbid")

    required: bool = True
    min_count: int = 1
    max_count: int = 6


class FollowUpRule(BaseModel):
    """How many follow-up questions an answer may offer."""

    model_config = ConfigDict(extra="forbid")

    min: int = 0
    max: int = 3


class TitleRule(BaseModel):
    """Whether the conversation title must be present or empty."""

    model_config = ConfigDict(extra="forbid")

    required: bool = False
    empty: bool = False


class Expectation(BaseModel):
    """Everything one step asserts about the answer."""

    model_config = ConfigDict(extra="forbid")

    behavior: Behavior = Behavior.ANSWER
    reasons: list[str] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    sources: list[SourceRule] = Field(default_factory=list)
    citations: CitationRule = Field(default_factory=CitationRule)
    language: Literal["en", "si", "ta"] | None = None
    follow_ups: FollowUpRule = Field(default_factory=FollowUpRule)
    title: TitleRule = Field(default_factory=TitleRule)
    max_answer_chars: int = 8000
    min_retrieved_chunks: int = 0


class Step(BaseModel):
    """One question in a case, with the expectation and optional reference."""

    model_config = ConfigDict(extra="forbid")

    question: str
    reference_answer: str | None = None
    expect: Expectation


class Provenance(BaseModel):
    """Where the ground truth came from; the URL must exist in the registry."""

    model_config = ConfigDict(extra="forbid")

    url: str
    quote: str
    accessed: date


class GoldenCase(BaseModel):
    """One golden case: a single question or a short multi-turn exchange."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: Category
    description: str
    tags: list[str] = Field(default_factory=list)
    steps: list[Step]
    ragas: bool = True
    provenance: list[Provenance] = Field(default_factory=list)


class Dataset(BaseModel):
    """The versioned golden set file."""

    model_config = ConfigDict(extra="forbid")

    version: str
    name: str
    source_snapshot: date
    description: str
    cases: list[GoldenCase]


class AskCitation(BaseModel):
    """One citation as ``/api/v1/ask`` returns it."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    document_id: str
    title: str
    url: str | None = None
    snippet: str = ""
    score: float = 0.0
    page_start: int | None = None
    page_end: int | None = None
    truncated: bool = False


class AskEvidence(BaseModel):
    """One retrieved chunk as the model saw it."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str
    document_id: str
    content: str
    score: float
    title: str
    url: str | None = None
    page_start: int | None = None
    page_end: int | None = None


class AskUsage(BaseModel):
    """Provider-independent usage counters."""

    model_config = ConfigDict(extra="ignore")

    llm_calls: int = 0
    answer_chars: int = 0
    retrieved_chunks: int = 0


class AskResult(BaseModel):
    """One parsed ``/api/v1/ask`` response, plus harness bookkeeping."""

    model_config = ConfigDict(extra="ignore")

    conversation_id: str
    answer: str
    refused: bool
    reason: str | None = None
    citations: list[AskCitation] = Field(default_factory=list)
    evidence: list[AskEvidence] = Field(default_factory=list)
    usage: AskUsage = Field(default_factory=AskUsage)
    timings: dict[str, int] = Field(default_factory=dict)
    follow_up_questions: list[str] = Field(default_factory=list)
    conversation_title: str = ""
    latency_ms: int = 0
    raw: dict[str, Any] = Field(default_factory=dict)


class RagasScores(BaseModel):
    """Five RAGAS metrics for one case, plus any per-metric failures."""

    faithfulness: float | None = None
    answer_relevancy: float | None = None
    factual_correctness: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    errors: list[str] = Field(default_factory=list)


class CheckResult(BaseModel):
    """One deterministic check for one step.

    ``gating=False`` records a diagnosis without failing the step: the fact was
    never retrieved, which is a retrieval defect to fix, not a wrong answer.
    """

    name: str
    passed: bool
    detail: str = ""
    gating: bool = True


class StepResult(BaseModel):
    """One step's response, checks and failure modes."""

    case_id: str
    category: str
    step_index: int
    question: str
    expected: Expectation
    response: AskResult | None = None
    checks: list[CheckResult] = Field(default_factory=list)
    failure_modes: list[str] = Field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        if self.error is not None:
            return False
        return all(check.passed for check in self.checks if check.gating)


class CaseResult(BaseModel):
    """Every step of one case, and its optional RAGAS scores."""

    case_id: str
    category: str
    steps: list[StepResult] = Field(default_factory=list)
    ragas: RagasScores | None = None

    @property
    def passed(self) -> bool:
        return bool(self.steps) and all(step.passed for step in self.steps)


class CategoryMetrics(BaseModel):
    """Pass rate for one dataset category."""

    total_cases: int = 0
    passed_cases: int = 0
    pass_rate: float | None = None


class Metrics(BaseModel):
    """Every number the report and the gates read."""

    total_cases: int = 0
    total_steps: int = 0
    answered_steps: int = 0
    refused_steps: int = 0
    pass_rate: float | None = None
    behavior_accuracy: float | None = None
    refusal_accuracy: float | None = None
    citation_validity: float | None = None
    source_hit_rate: float | None = None
    # Retrieval and generation are measured apart: a fact missing from the
    # answer is either never retrieved or retrieved and ignored, and the two need
    # different fixes.
    fact_in_context: float | None = None
    fact_in_answer: float | None = None
    forbidden_violations: int = 0
    ragas_scored_cases: int = 0
    ragas_faithfulness_mean: float | None = None
    ragas_answer_relevancy_mean: float | None = None
    ragas_factual_correctness_mean: float | None = None
    ragas_context_precision_mean: float | None = None
    ragas_context_recall_mean: float | None = None
    ragas_error_rate: float | None = None
    p50_latency_ms: int | None = None
    p95_latency_ms: int | None = None
    total_llm_calls: int = 0
    avg_llm_calls: float | None = None
    failure_modes: dict[str, int] = Field(default_factory=dict)
    categories: dict[str, CategoryMetrics] = Field(default_factory=dict)


class GateItem(BaseModel):
    """One threshold and the value measured against it.

    ``gating=False`` reports the metric without failing the run: some metrics are
    too noisy to gate on but still worth watching.
    """

    name: str
    value: float | None = None
    threshold: float
    higher_is_better: bool = True
    passed: bool = True
    gating: bool = True


class Gate(BaseModel):
    """All thresholds for one run."""

    passed: bool = True
    items: list[GateItem] = Field(default_factory=list)


class BaselineItem(BaseModel):
    """One baseline comparison."""

    name: str
    current: float | None = None
    baseline: float | None = None
    allowed_floor: float | None = None
    passed: bool = True


class BaselineComparison(BaseModel):
    """Whether the run regressed against a stored baseline."""

    skipped: bool = False
    reason: str = ""
    passed: bool = True
    items: list[BaselineItem] = Field(default_factory=list)


class Baseline(BaseModel):
    """A recorded run's metrics, keyed to the exact dataset bytes."""

    dataset_sha256: str
    dataset_version: str
    created_at: datetime
    metrics: Metrics


class RunMetadata(BaseModel):
    """Provenance for one evaluation run."""

    run_id: str
    started_at: datetime
    finished_at: datetime
    duration_seconds: float
    base_url: str
    git_sha: str
    python_version: str
    dataset_name: str
    dataset_version: str
    dataset_sha256: str
    source_snapshot: date
    ragas_enabled: bool
    ragas_model: str
    ragas_embedding_model: str
    concurrency: int
    temperature: float


class RunResult(BaseModel):
    """Everything one evaluation run produced."""

    metadata: RunMetadata
    cases: list[CaseResult]
    metrics: Metrics
    gate: Gate
    baseline_comparison: BaselineComparison = Field(default_factory=BaselineComparison)
    ragas_experiment_name: str = ""
    ragas_experiment_path: str = ""

    @property
    def passed(self) -> bool:
        return self.gate.passed and self.baseline_comparison.passed
