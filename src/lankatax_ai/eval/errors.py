"""Failures the evaluation harness raises."""

from __future__ import annotations

__all__ = ["DatasetError", "EvalApiError", "EvalError", "EvalRateLimitError"]


class EvalError(Exception):
    """Base class for every harness failure."""


class DatasetError(EvalError):
    """The golden dataset is unreadable or invalid."""


class EvalApiError(EvalError):
    """``/api/v1/ask`` answered with an error the harness cannot retry past."""

    def __init__(self, status: int | None, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}" if code else detail)
        self.status = status
        self.code = code
        self.detail = detail


class EvalRateLimitError(EvalError):
    """The API's quota rejected the sweep; the run must be restarted."""
