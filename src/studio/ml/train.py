"""Shared training constants and errors.

Training itself lives in ``studio.ml.automl`` (Phase 5C), which replaced the single
RandomForest that used to be here.
"""

from typing import Literal

Task = Literal["classification", "regression"]
MIN_ROWS = 20


class TrainingError(ValueError):
    """The data or request can't be trained on; the message is safe to show a user."""
