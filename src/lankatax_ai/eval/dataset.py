"""Load, hash and validate the YAML golden dataset.

The dataset is split so no single file is too large to read: a manifest
(``eval/datasets/ird-core-v1.yaml``) declares the metadata and the case files,
and each case file holds the cases of one category. The SHA-256 covers the
manifest and every include, in declaration order, so changing any case
invalidates a stored baseline.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lankatax_ai.backend.guardrails.types import GuardrailReason
from lankatax_ai.eval.errors import DatasetError
from lankatax_ai.eval.types import Behavior, Dataset, GoldenCase, Step

__all__ = [
    "DEFAULT_DATASET_PATH",
    "CaseFile",
    "LoadedDataset",
    "Manifest",
    "load_dataset",
    "validate_dataset",
]

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[3] / "eval/datasets/ird-core-v1.yaml"

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")
_MAX_QUESTION_CHARS = 2000
_MAX_CITATIONS = 6
_REASONS = {reason.value for reason in GuardrailReason}
_NO_PROVENANCE_CATEGORIES = {"refusal", "meta"}


class Manifest(BaseModel):
    """The entry file: metadata plus the case files to merge."""

    model_config = ConfigDict(extra="forbid")

    version: str
    name: str
    source_snapshot: date
    description: str
    includes: list[str] = Field(min_length=1)


class CaseFile(BaseModel):
    """One category's cases."""

    model_config = ConfigDict(extra="forbid")

    cases: list[GoldenCase]


@dataclass(frozen=True)
class LoadedDataset:
    """A validated dataset plus the digest of every file it was parsed from."""

    dataset: Dataset
    path: Path
    sha256: str
    files: tuple[Path, ...] = ()

    def iter_steps(self) -> Iterator[tuple[GoldenCase, int, Step]]:
        for case in self.dataset.cases:
            for index, step in enumerate(case.steps):
                yield case, index, step


def load_dataset(path: Path) -> LoadedDataset:
    """Read the manifest and every case file, then validate the merged dataset."""
    digest = hashlib.sha256()
    manifest_raw = _read(path)
    digest.update(path.name.encode() + b"\0" + manifest_raw + b"\0")

    try:
        manifest = Manifest.model_validate(_yaml(path, manifest_raw))
    except ValidationError as error:
        raise DatasetError(f"{path}: {error}") from error

    cases: list[GoldenCase] = []
    files = [path]
    root = path.parent.resolve()
    for include in manifest.includes:
        include_path, include_raw = _resolve_include(path, root, include)
        digest.update(include.encode() + b"\0" + include_raw + b"\0")
        try:
            case_file = CaseFile.model_validate(_yaml(include_path, include_raw))
        except ValidationError as error:
            raise DatasetError(f"{include_path}: {error}") from error
        cases.extend(case_file.cases)
        files.append(include_path)

    try:
        dataset = Dataset(
            version=manifest.version,
            name=manifest.name,
            source_snapshot=manifest.source_snapshot,
            description=manifest.description,
            cases=cases,
        )
    except ValidationError as error:
        raise DatasetError(f"{path}: {error}") from error

    errors = validate_dataset(dataset)
    if errors:
        raise DatasetError("\n".join(errors))
    return LoadedDataset(
        dataset=dataset,
        path=path,
        sha256=digest.hexdigest(),
        files=tuple(files),
    )


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise DatasetError(f"{path}: cannot read dataset file: {error}") from error


def _yaml(path: Path, raw: bytes) -> object:
    try:
        payload = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise DatasetError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(payload, dict):
        raise DatasetError(f"{path}: expected a YAML mapping at the top level")
    return payload


def _resolve_include(manifest: Path, root: Path, include: str) -> tuple[Path, bytes]:
    """Resolve one include, refusing paths that leave the dataset directory."""
    candidate = Path(include)
    if candidate.is_absolute():
        raise DatasetError(f"{manifest}: include {include!r} must be a relative path")
    resolved = (manifest.parent / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise DatasetError(f"{manifest}: include {include!r} escapes the dataset directory")
    return resolved, _read(resolved)


def validate_dataset(dataset: Dataset) -> list[str]:
    """Return every structural problem with ``dataset``; empty means valid."""
    errors: list[str] = []

    duplicates = [
        case_id for case_id, count in Counter(c.id for c in dataset.cases).items() if count > 1
    ]
    for case_id in sorted(duplicates):
        errors.append(f"duplicate case id: {case_id}")

    for case in dataset.cases:
        prefix = case.id or "<missing id>"
        if not _ID_RE.match(case.id):
            errors.append(f"{prefix}: id must match {_ID_RE.pattern}")

        if not case.steps:
            errors.append(f"{prefix}: has no steps")

        if case.category not in _NO_PROVENANCE_CATEGORIES and not case.provenance:
            errors.append(f"{prefix}: provenance is required for category {case.category}")

        for index, step in enumerate(case.steps):
            where = f"{prefix}[{index}]"
            question = step.question.strip()
            if not question:
                errors.append(f"{where}: question is blank")
            elif len(question) > _MAX_QUESTION_CHARS:
                errors.append(f"{where}: question exceeds {_MAX_QUESTION_CHARS} characters")
            errors.extend(_validate_expectation(where, step))

    return errors


def _validate_expectation(where: str, step: Step) -> list[str]:
    errors: list[str] = []
    expect = step.expect

    if expect.behavior is Behavior.ANSWER:
        if not step.reference_answer:
            errors.append(f"{where}: answer step needs a reference_answer")
        if not expect.facts and not expect.sources:
            errors.append(f"{where}: answer step needs at least one fact or source")
    else:
        if not expect.reasons:
            errors.append(f"{where}: refusal step needs at least one reason")
        for reason in expect.reasons:
            if reason not in _REASONS:
                errors.append(f"{where}: unknown refusal reason {reason!r}")

    for fact in expect.facts:
        if not fact.any_of and not fact.regex:
            errors.append(f"{where}: fact {fact.name!r} needs any_of or regex")
        if fact.regex is not None:
            try:
                re.compile(fact.regex)
            except re.error as error:
                errors.append(f"{where}: fact {fact.name!r} has invalid regex: {error}")

    for rule in expect.sources:
        if not rule.any_of or not all(value.strip() for value in rule.any_of):
            errors.append(f"{where}: source rule has an empty any_of")

    citations = expect.citations
    if citations.min_count < 0:
        errors.append(f"{where}: citations.min_count must be >= 0")
    if citations.max_count > _MAX_CITATIONS:
        errors.append(f"{where}: citations.max_count must be <= {_MAX_CITATIONS}")
    if citations.min_count > citations.max_count:
        errors.append(f"{where}: citations.min_count exceeds max_count")
    if citations.required and citations.min_count < 1:
        errors.append(f"{where}: required citations need min_count >= 1")

    if expect.follow_ups.min < 0 or expect.follow_ups.max < 0:
        errors.append(f"{where}: follow_ups bounds must be >= 0")
    if expect.follow_ups.min > expect.follow_ups.max:
        errors.append(f"{where}: follow_ups.min exceeds max")
    if expect.max_answer_chars < 1 or expect.min_retrieved_chunks < 0:
        errors.append(f"{where}: answer length and chunk bounds must be non-negative")

    return errors
