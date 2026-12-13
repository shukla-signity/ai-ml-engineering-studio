"""Metrics for every task, and the choice of the primary one.

All scores here are plain numbers computed from predictions. ``oriented`` turns the
primary metric into "higher is better" so selection code never has to know which way a
metric points.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    mean_absolute_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)

IMBALANCED_BELOW = 0.20  # minority share under which accuracy and ROC-AUC mislead
CALIBRATION_BINS = 10

# primary metric -> (sklearn scorer name for CV, True when a bigger number is better)
PRIMARY = {
    "pr_auc": ("average_precision", True),
    "roc_auc": ("roc_auc", True),
    "f1_macro": ("f1_macro", True),
    "mae": ("neg_mean_absolute_error", False),
    "wape": (None, False),
}


def primary_metric(task: str, y: pd.Series | None = None) -> str:
    """PR-AUC when a binary target is imbalanced, otherwise ROC-AUC; macro-F1 for several
    classes; MAE for regression; WAPE for forecasts."""
    if task == "binary":
        share = y.value_counts(normalize=True).min() if y is not None else 0.5
        return "pr_auc" if share < IMBALANCED_BELOW else "roc_auc"
    return {"multiclass": "f1_macro", "regression": "mae", "forecast": "wape"}[task]


def oriented(metric: str, value: float) -> float:
    """The metric as a "higher is better" number."""
    return value if PRIMARY[metric][1] else -value


def classification_metrics(
    y_true: pd.Series, proba: np.ndarray, classes: np.ndarray
) -> dict[str, Any]:
    """``proba`` has one column per entry of ``classes`` (sorted, as sklearn orders them)."""
    classes = np.asarray(classes)
    pred = classes[np.argmax(proba, axis=1)]
    labels = [str(c) for c in classes]
    p, r, f, support = precision_recall_fscore_support(
        y_true, pred, labels=classes, average=None, zero_division=0
    )
    out: dict[str, Any] = {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "f1_macro": float(f.mean()),
        "per_class": {
            lab: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(support[i]),
            }
            for i, lab in enumerate(labels)
        },  # fmt: skip
        "confusion_matrix": {
            "labels": labels,
            "matrix": confusion_matrix(y_true, pred, labels=classes).tolist(),
        },
    }
    present = pd.Series(y_true).nunique()
    if len(classes) == 2 and present == 2:
        pos = (np.asarray(y_true) == classes[1]).astype(int)
        score = proba[:, 1]
        out["roc_auc"] = float(roc_auc_score(pos, score))
        out["pr_auc"] = float(average_precision_score(pos, score))
        out["brier"] = float(brier_score_loss(pos, score))
        out["calibration"] = calibration_curve(pos, score)
    elif len(classes) > 2 and present == len(classes):
        out["roc_auc"] = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    return out


def calibration_curve(y: np.ndarray, score: np.ndarray, bins: int = CALIBRATION_BINS) -> list:
    """Predicted probability vs how often the event happened, in equal-width bins."""
    idx = np.minimum((score * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({"predicted": float(score[m].mean()), "observed": float(y[m].mean()),
                         "n": int(m.sum())})  # fmt: skip
    return rows


def wape(y_true, pred) -> float:
    denom = float(np.abs(y_true).sum())
    return float(np.abs(np.asarray(y_true) - np.asarray(pred)).sum() / denom) if denom else np.inf


def regression_metrics(y_true, pred) -> dict[str, Any]:
    y, p = np.asarray(y_true, dtype=float), np.asarray(pred, dtype=float)
    out: dict[str, Any] = {
        "n": len(y),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "r2": float(r2_score(y, p)) if len(y) > 1 else None,
        "wape": wape(y, p),
    }
    # MAPE explodes when actuals are near zero, so it is only reported when they are not.
    scale = np.abs(y).mean()
    if len(y) and np.abs(y).min() > 0.01 * scale:
        out["mape"] = float(np.mean(np.abs((y - p) / y)))
    else:
        out["mape"] = None
        out["mape_note"] = "not reported: some actual values are at or near zero"
    return out


def forecast_metrics(
    y_true: np.ndarray, pred: np.ndarray, step: np.ndarray, baseline_wape: float | None = None
) -> dict[str, Any]:
    """Regression metrics plus the mean absolute error at each horizon step (1..H)."""
    out = regression_metrics(y_true, pred)
    err = np.abs(np.asarray(y_true, dtype=float) - np.asarray(pred, dtype=float))
    out["error_by_step"] = {int(s): float(err[step == s].mean()) for s in sorted(np.unique(step))}
    if baseline_wape:
        out["skill_vs_baseline"] = float(1 - out["wape"] / baseline_wape)
    return out
