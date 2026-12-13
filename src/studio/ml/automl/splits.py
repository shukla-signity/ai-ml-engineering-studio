"""Train/test splits. The test set is cut first and not looked at until the very end.

* Rows that are exact duplicates are removed before anything is split, so a copy of a row
  cannot land in both train and test.
* When rows belong to an entity (a customer), whole entities go to one side.
* Time series are cut chronologically: test = the last ``horizon`` periods, validation =
  the ``horizon`` periods before it.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)

SEED = 42
TEST_SHARE = 0.2
MAX_FOLDS = 5


def dedupe(X: pd.DataFrame, y: pd.Series, groups: pd.Series | None = None):
    """Drop exact duplicate (features, target) rows. Returns (X, y, groups, n_removed)."""
    key = X.assign(__y=y.to_numpy())
    # str() makes unhashable cells (lists) comparable; the frame itself is not modified.
    dup = key.astype(str).duplicated(keep="first").to_numpy()
    keep = ~dup
    return (
        X[keep].reset_index(drop=True),
        y[keep].reset_index(drop=True),
        None if groups is None else groups[keep].reset_index(drop=True),
        int(dup.sum()),
    )


def n_folds(y: pd.Series, classification: bool, n: int) -> int:
    """5 folds, fewer when a class is too small to put in every fold."""
    k = MAX_FOLDS
    if classification:
        k = min(k, int(y.value_counts().min()))
    return max(2, min(k, n // 10 if n >= 20 else 2))


def holdout(X, y, groups, classification: bool):
    """(train_idx, test_idx). Stratified when classifying, grouped when there are groups."""
    idx = np.arange(len(X))
    if groups is not None:
        k = int(round(1 / TEST_SHARE))
        cv = (
            StratifiedGroupKFold(k, shuffle=True, random_state=SEED)
            if classification
            else GroupKFold(k)
        )
        train, test = next(cv.split(X, y, groups))
        return train, test
    strat = y if classification and y.value_counts().min() >= 2 else None
    return train_test_split(idx, test_size=TEST_SHARE, random_state=SEED, stratify=strat)


def cv_splitter(y: pd.Series, groups, classification: bool, k: int):
    """A splitter for hyper-parameter search; it needs ``groups`` passed to ``split``."""
    if groups is not None:
        if classification:
            return StratifiedGroupKFold(k, shuffle=True, random_state=SEED)
        return GroupKFold(k)
    if classification:
        return StratifiedKFold(k, shuffle=True, random_state=SEED)
    return KFold(k, shuffle=True, random_state=SEED)


def chronological(periods: pd.DatetimeIndex, horizon: int) -> dict[str, pd.DatetimeIndex]:
    """Split a sorted, regular set of periods: train | validation (H) | test (H)."""
    periods = pd.DatetimeIndex(sorted(periods.unique()))
    if len(periods) < 3 * horizon:
        raise ValueError(f"need at least {3 * horizon} periods of history, have {len(periods)}")
    return {
        "train": periods[: -2 * horizon],
        "validation": periods[-2 * horizon : -horizon],
        "test": periods[-horizon:],
    }
