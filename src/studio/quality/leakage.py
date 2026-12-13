"""Leakage screening: how well can ONE feature, on its own, predict the target?

A feature that does that almost perfectly is usually derived from the target or only
known after the outcome (a refund amount when predicting refunds). Models trained with
it look brilliant in testing and fail in real use, so such columns are flagged, and the
extreme ones excluded.

The score is measured out-of-fold (3-fold CV), so a feature can't score well by
memorising: it is 0 for chance level and 1 for perfect, for both task types.
  classification: balanced accuracy, rescaled so chance (1/k) is 0
  regression:     R squared, floored at 0
"""

import re
from typing import Literal

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from studio.quality.config import Thresholds

Task = Literal["classification", "regression"]
POST_OUTCOME_NAME = re.compile(
    r"outcome|result|resolution|resolved|refund|chargeback|churn|cancel|closed|settled",
    re.IGNORECASE,
)


def _folds(y: np.ndarray, task: Task, t: Thresholds):
    if task == "classification":
        _, counts = np.unique(y, return_counts=True)
        if counts.min() >= t.leakage_folds:
            return list(
                StratifiedKFold(t.leakage_folds, shuffle=True, random_state=t.seed).split(y, y)
            )
    return list(KFold(t.leakage_folds, shuffle=True, random_state=t.seed).split(y))


def _score(y_true: np.ndarray, pred: np.ndarray, task: Task) -> float:
    if task == "regression":
        return float(max(r2_score(y_true, pred), 0.0))
    k = len(np.unique(y_true))
    if k < 2:
        return 0.0
    ba = balanced_accuracy_score(y_true, pred)
    return float(min(max((ba - 1 / k) / (1 - 1 / k), 0.0), 1.0))


def _tree(task: Task, n: int, t: Thresholds):
    leaf = max(5, n // 200)
    if task == "classification":
        return DecisionTreeClassifier(max_depth=4, min_samples_leaf=leaf, random_state=t.seed)
    return DecisionTreeRegressor(max_depth=4, min_samples_leaf=leaf, random_state=t.seed)


def _numeric_oof(x: np.ndarray, y: np.ndarray, folds, task: Task, t: Thresholds) -> np.ndarray:
    # Missing values get a value below everything else, so "is missing" is itself usable.
    finite = np.isfinite(x)
    fill = (x[finite].min() - 1.0) if finite.any() else -1.0
    X = np.where(finite, x, fill).reshape(-1, 1)
    pred = np.empty(len(y), dtype=y.dtype)
    for train, val in folds:
        model = _tree(task, len(train), t).fit(X[train], y[train])
        pred[val] = model.predict(X[val])
    return pred


def _category_oof(codes: np.ndarray, y: np.ndarray, folds, task: Task) -> np.ndarray:
    """Each category predicts its training-fold majority class / mean; unseen categories
    get the overall majority / mean."""
    pred = np.empty(len(y), dtype=y.dtype)
    for train, val in folds:
        frame = pd.DataFrame({"c": codes[train], "y": y[train]})
        if task == "regression":
            table = frame.groupby("c")["y"].mean()
            fallback = frame["y"].mean()
        else:
            table = pd.crosstab(frame["c"], frame["y"]).idxmax(axis=1)
            fallback = frame["y"].value_counts().idxmax()
        mapped = pd.Series(codes[val]).map(table)
        pred[val] = mapped.fillna(fallback).to_numpy().astype(y.dtype)
    return pred


def feature_strengths(
    frame: pl.DataFrame,
    target: str,
    task: Task,
    features: dict[str, str],
    t: Thresholds,
) -> dict[str, float]:
    """features maps column -> 'numeric' | 'categorical'. Returns column -> strength."""
    data = frame.filter(pl.col(target).is_not_null())
    if task == "regression":
        y = data[target].cast(pl.Float64).to_numpy()
        keep = np.isfinite(y)
    else:
        y_codes, _ = pd.factorize(data[target].to_pandas())
        y, keep = y_codes.astype(np.int64), np.ones(len(y_codes), dtype=bool)
    if not keep.all():
        data, y = data.filter(pl.Series(keep)), y[keep]
    if len(y) < t.leakage_min_rows or len(np.unique(y)) < 2:
        return {}

    folds = _folds(y, task, t)
    out: dict[str, float] = {}
    for name, kind in list(features.items())[: t.leakage_max_features]:
        col = data[name]
        if kind == "numeric":
            x = col.cast(pl.Float64).to_numpy()
            pred = _numeric_oof(x, y, folds, task, t)
        else:
            codes, _ = pd.factorize(col.cast(pl.String).fill_null("\0missing").to_pandas())
            pred = _category_oof(codes, y, folds, task)
        out[name] = _score(y, pred, task)
    return out
