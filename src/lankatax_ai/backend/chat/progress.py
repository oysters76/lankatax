"""Live progress reporting for one ask run.

Nodes call :func:`report` at real stage boundaries; the caller that wants the
events (the streaming endpoint) installs a sink with :func:`reporting`. A
context variable carries the sink, so the graph's ``ainvoke`` signature stays
the same and a run without a sink pays nothing.

Labels are plain text (no markup): the web client renders them as HTML.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

__all__ = [
    "ProgressEvent",
    "ProgressSink",
    "Stage",
    "Status",
    "plural",
    "report",
    "reporting",
]

logger = logging.getLogger(__name__)

Stage = Literal["guard_input", "condense", "retrieve", "answer", "guard_output"]
Status = Literal["active", "done"]


@dataclasses.dataclass(frozen=True, slots=True)
class ProgressEvent:
    """One stage starting or finishing."""

    stage: Stage
    status: Status
    label: str
    detail: dict[str, int] = dataclasses.field(default_factory=dict)


ProgressSink = Callable[[ProgressEvent], None]

_sink: ContextVar[ProgressSink | None] = ContextVar("lankatax_progress_sink", default=None)

GUARD_INPUT_ACTIVE = "Checking your question"
GUARD_INPUT_DONE = "Question checked"
GUARD_INPUT_UNCHECKED = "Question accepted"
CONDENSE_ACTIVE = "Reading the conversation"
CONDENSE_DONE = "Conversation read"
CONDENSE_SKIPPED = "Using your question as asked"
RETRIEVE_ACTIVE = "Searching IRD documents"
RETRIEVE_ACTIVE_SIZED = "Searching {documents} IRD documents"
RETRIEVE_DONE = "Found {passages} in {documents}"
RETRIEVE_DONE_NONE = "No matching passages found"
ANSWER_ACTIVE = "Drafting an answer with citations"
ANSWER_DONE = "Answer drafted"
ANSWER_STRICT_ACTIVE = "Rewriting so every claim is sourced"
ANSWER_STRICT_DONE = "Answer rewritten"
GUARD_OUTPUT_ACTIVE = "Checking every claim against the sources"
GUARD_OUTPUT_OK = "Every claim matched to a source"
GUARD_OUTPUT_UNCHECKED = "Citations checked"
GUARD_OUTPUT_FORMAT_RETRY = "Citations need fixing, retrying"
GUARD_OUTPUT_FORMAT_FAILED = "Answer did not pass checks"
GUARD_OUTPUT_RETRY = "A claim lacked support, tightening"
GUARD_OUTPUT_REFUSED = "Claims not supported by the sources"


def plural(count: int, noun: str) -> str:
    """``1 passage``, ``3 passages``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def report(
    stage: Stage,
    status: Status,
    label: str,
    **detail: int,
) -> None:
    """Send one event to the installed sink, if any. Never raises."""
    sink = _sink.get()
    if sink is None:
        return
    try:
        sink(ProgressEvent(stage=stage, status=status, label=label, detail=dict(detail)))
    except Exception:
        logger.warning("Progress sink failed; continuing the ask run", exc_info=True)


@contextmanager
def reporting(sink: ProgressSink) -> Iterator[None]:
    """Install ``sink`` for the duration of the block (and tasks started in it)."""
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)
