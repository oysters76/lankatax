"""Dataset validation tests: schema, provenance and the shipped golden set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lankatax_ai.eval.dataset import (
    DEFAULT_DATASET_PATH,
    LoadedDataset,
    load_dataset,
    validate_dataset,
)
from lankatax_ai.eval.errors import DatasetError
from lankatax_ai.eval.types import (
    CitationRule,
    Dataset,
    Expectation,
    Fact,
    GoldenCase,
    Provenance,
    SourceRule,
    Step,
)
from tests.eval_helpers import default_expect, make_case

pytestmark = pytest.mark.unit

URLS_JSON = (
    Path(__file__).parent.parent
    / "src"
    / "lankatax_ai"
    / "backend"
    / "scraper"
    / "data"
    / "urls.json"
)


def _dataset(*cases: GoldenCase) -> Dataset:
    return Dataset(
        version="1.0.0",
        name="test set",
        source_snapshot="2026-12-13",
        description="test",
        cases=list(cases),
    )


def _errors(*cases: GoldenCase) -> str:
    return "\n".join(validate_dataset(_dataset(*cases)))


def test_the_shipped_dataset_loads_with_the_expected_shape() -> None:
    loaded = load_dataset(DEFAULT_DATASET_PATH)

    assert isinstance(loaded, LoadedDataset)
    assert len(loaded.dataset.cases) == 43
    assert len(list(loaded.iter_steps())) == 44
    assert len(loaded.sha256) == 64
    assert loaded.files[0] == DEFAULT_DATASET_PATH
    assert len(loaded.files) == 10


def test_no_dataset_file_is_too_long_to_read() -> None:
    loaded = load_dataset(DEFAULT_DATASET_PATH)

    long_files = {
        path.name: len(path.read_text(encoding="utf-8").splitlines())
        for path in loaded.files
        if path.name != DEFAULT_DATASET_PATH.name
    }

    assert max(long_files.values()) <= 300, long_files
    assert long_files, "expected the dataset to be split into case files"


def test_the_shipped_dataset_covers_every_category() -> None:
    loaded = load_dataset(DEFAULT_DATASET_PATH)

    assert {case.category for case in loaded.dataset.cases} == {
        "rate",
        "threshold",
        "deadline",
        "procedure",
        "refusal",
        "meta",
        "multilingual",
        "pii",
        "multi_turn",
    }


def test_every_provenance_url_is_a_registered_ird_page() -> None:
    registered = {entry["url"] for entry in json.loads(URLS_JSON.read_text(encoding="utf-8"))}
    loaded = load_dataset(DEFAULT_DATASET_PATH)

    unknown = [
        (case.id, source.url)
        for case in loaded.dataset.cases
        for source in case.provenance
        if source.url not in registered
    ]

    assert not unknown, unknown


def test_answer_cases_carry_facts_sources_and_a_reference() -> None:
    loaded = load_dataset(DEFAULT_DATASET_PATH)

    for case in loaded.dataset.cases:
        if case.category in {"refusal", "meta"}:
            continue
        for step in case.steps:
            assert step.reference_answer, case.id
            assert step.expect.facts or step.expect.sources, case.id


def test_refusals_and_meta_cases_skip_ragas() -> None:
    loaded = load_dataset(DEFAULT_DATASET_PATH)
    deterministic_only = {"refusal", "meta", "pii", "multilingual"}

    for case in loaded.dataset.cases:
        if case.category in deterministic_only:
            assert case.ragas is False, case.id


def test_duplicate_ids_are_rejected() -> None:
    errors = _errors(make_case(case_id="same-id"), make_case(case_id="same-id"))

    assert "duplicate case id: same-id" in errors


def test_short_or_uppercase_ids_are_rejected() -> None:
    errors = _errors(make_case(case_id="VAT"))

    assert "id must match" in errors


def test_a_blank_question_is_rejected() -> None:
    case = make_case()
    case.steps[0].question = "   "

    assert "question is blank" in _errors(case)


def test_an_answer_step_without_a_reference_is_rejected() -> None:
    case = make_case(reference=None)

    assert "needs a reference_answer" in _errors(case)


def test_an_answer_step_without_facts_or_sources_is_rejected() -> None:
    case = make_case(expect=Expectation())

    assert "needs at least one fact or source" in _errors(case)


def test_a_refusal_without_a_reason_is_rejected() -> None:
    case = make_case(
        case_id="refusal-case",
        category="refusal",
        reference=None,
        ragas=False,
        expect=Expectation(behavior="refuse"),  # type: ignore[arg-type]
    )

    assert "refusal step needs at least one reason" in _errors(case)


def test_an_unknown_refusal_reason_is_rejected() -> None:
    case = make_case(
        case_id="refusal-case",
        category="refusal",
        reference=None,
        ragas=False,
        expect=Expectation(behavior="refuse", reasons=["because"]),  # type: ignore[arg-type]
    )

    assert "unknown refusal reason" in _errors(case)


def _with_citations(rule: CitationRule) -> GoldenCase:
    expect = default_expect()
    expect.citations = rule
    return make_case(expect=expect)


def test_citation_bounds_are_validated() -> None:
    assert "min_count exceeds max_count" in _errors(
        _with_citations(CitationRule(min_count=4, max_count=2))
    )
    assert "required citations need min_count >= 1" in _errors(
        _with_citations(CitationRule(required=True, min_count=0))
    )
    assert "max_count must be <= 6" in _errors(_with_citations(CitationRule(max_count=9)))


def test_source_rules_need_a_value() -> None:
    case = make_case(expect=Expectation(facts=[Fact(name="r", any_of=["18%"])], sources=[SourceRule(any_of=[])]))  # fmt: skip

    assert "source rule has an empty any_of" in _errors(case)


def test_a_fact_needs_any_of_or_a_regex() -> None:
    case = make_case(expect=Expectation(facts=[Fact(name="empty")], sources=[SourceRule(any_of=["VAT"])]))  # fmt: skip

    assert "needs any_of or regex" in _errors(case)


def test_an_invalid_fact_regex_is_rejected() -> None:
    case = make_case(
        expect=Expectation(
            facts=[Fact(name="broken", regex="([")], sources=[SourceRule(any_of=["VAT"])]
        )
    )

    assert "invalid regex" in _errors(case)


def test_provenance_is_required_outside_refusal_and_meta() -> None:
    case = make_case(provenance=[])
    case.provenance = []

    assert "provenance is required" in _errors(case)


def test_refusal_cases_do_not_need_provenance() -> None:
    case = GoldenCase(
        id="refusal-case",
        category="refusal",
        description="d",
        ragas=False,
        steps=[
            Step(
                question="Weather?",
                expect=Expectation(behavior="refuse", reasons=["off_topic"]),  # type: ignore[arg-type]
            )
        ],
    )

    assert validate_dataset(_dataset(case)) == []


def test_an_unreadable_file_raises_dataset_error(tmp_path: Path) -> None:
    missing = tmp_path / "nope.yaml"

    with pytest.raises(DatasetError):
        load_dataset(missing)


def test_invalid_yaml_raises_dataset_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("version: [unclosed", encoding="utf-8")

    with pytest.raises(DatasetError):
        load_dataset(path)


def test_invalid_structure_raises_dataset_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("version: '1.0.0'\n", encoding="utf-8")

    with pytest.raises(DatasetError):
        load_dataset(path)


MANIFEST = """version: '1.0.0'
name: minimal
source_snapshot: 2026-12-13
description: minimal
includes:
  - cases.yaml
"""

CASE = """cases:
  - id: minimal-case
    category: rate
    description: d
    steps:
      - question: What is the VAT rate?
        reference_answer: 18%.
        expect:
          facts:
            - name: rate
              any_of: ['18%']
    provenance:
      - url: https://www.ird.gov.lk/x
        quote: 18%
        accessed: 2026-12-13
"""


def _write_dataset(root: Path, manifest: str = MANIFEST, cases: str = CASE) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "cases.yaml").write_text(cases, encoding="utf-8")
    path = root / "dataset.yaml"
    path.write_text(manifest, encoding="utf-8")
    return path


def test_a_valid_dataset_round_trips(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path)

    loaded = load_dataset(path)

    assert loaded.dataset.cases[0].id == "minimal-case"
    assert loaded.sha256 == load_dataset(path).sha256
    assert loaded.files == (path, tmp_path / "cases.yaml")


def test_the_digest_changes_when_a_case_file_changes(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path)
    before = load_dataset(path).sha256

    (tmp_path / "cases.yaml").write_text(CASE.replace("18%.", "15%."), encoding="utf-8")

    assert load_dataset(path).sha256 != before


def test_a_missing_include_is_reported(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path)
    (tmp_path / "cases.yaml").unlink()

    with pytest.raises(DatasetError, match="cannot read dataset file"):
        load_dataset(path)


def test_an_include_may_not_escape_the_dataset_directory(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path, manifest=MANIFEST.replace("cases.yaml", "../cases.yaml"))

    with pytest.raises(DatasetError, match="escapes the dataset directory"):
        load_dataset(path)


def test_an_absolute_include_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside.yaml"
    outside.write_text(CASE, encoding="utf-8")
    path = _write_dataset(tmp_path / "inner", manifest=MANIFEST.replace("cases.yaml", str(outside)))

    with pytest.raises(DatasetError, match="must be a relative path"):
        load_dataset(path)


def test_a_manifest_without_includes_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    path = root / "dataset.yaml"
    path.write_text(MANIFEST.split("includes:")[0], encoding="utf-8")

    with pytest.raises(DatasetError):
        load_dataset(path)


def test_duplicate_ids_across_case_files_are_rejected(tmp_path: Path) -> None:
    manifest = MANIFEST + "  - more.yaml\n"
    path = _write_dataset(tmp_path, manifest=manifest)
    (tmp_path / "more.yaml").write_text(CASE, encoding="utf-8")

    with pytest.raises(DatasetError, match="duplicate case id: minimal-case"):
        load_dataset(path)


def test_a_case_file_without_a_cases_key_is_rejected(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path, cases="id: minimal-case\n")

    with pytest.raises(DatasetError):
        load_dataset(path)


def test_provenance_requires_a_quote_and_date() -> None:
    with pytest.raises(ValueError):
        Provenance(url="https://www.ird.gov.lk/x", accessed="2026-12-13")  # type: ignore[call-arg]
