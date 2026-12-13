"""Golden-set evaluation for LankaTax answers.

``run_evaluation`` drives ``/api/v1/ask`` over a versioned IRD dataset, grades
every step deterministically and (optionally) scores the answers with RAGAS.
"""

from __future__ import annotations

from lankatax_ai.eval.dataset import DEFAULT_DATASET_PATH, load_dataset
from lankatax_ai.eval.runner import run_evaluation

__all__ = ["DEFAULT_DATASET_PATH", "load_dataset", "run_evaluation"]
