"""The model card: what a model learned, how good it is, and where it should not be trusted.

Built once when the model is trained and stored as ``card.json``. Everything in it is computed
from numbers, not written by an AI. Two parts use data the model was *not* tuned on:

* feature importance is measured on the held-out test rows (shuffle one column, see how much
  the score drops); it is a description, nothing is chosen from it;
* the learning curve uses cross-validation inside the training rows, so the test set is still
  looked at only once for scoring.
"""

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import learning_curve

from studio.ml.automl import metrics as M

IMPORTANCE_ROWS = 2000
IMPORTANCE_REPEATS = 5
IMPORTANCE_TOP = 15
CURVE_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
CURVE_MAX_ROWS = 60_000  # a learning curve refits the model ~25 times; skip on huge data


def _importances(best, X_te, y_te, scoring, seed: int) -> dict[str, Any]:
    n = min(len(X_te), IMPORTANCE_ROWS)
    idx = np.random.default_rng(seed).permutation(len(X_te))[:n]
    Xs, ys = X_te.iloc[idx], y_te.iloc[idx]
    res = permutation_importance(
        best, Xs, ys, scoring=scoring, n_repeats=IMPORTANCE_REPEATS, random_state=seed, n_jobs=1
    )
    order = np.argsort(res.importances_mean)[::-1][:IMPORTANCE_TOP]
    return {
        "method": "permutation importance on the held-out test rows",
        "rows_used": int(n),
        "unit": "drop in the model's score when this column is shuffled",
        "features": [
            {"feature": str(X_te.columns[i]), "importance": float(res.importances_mean[i]),
             "std": float(res.importances_std[i])}
            for i in order
        ],
    }  # fmt: skip


def _curve(best, X_tr, y_tr, g_tr, cv, scoring, metric: str) -> dict[str, Any]:
    sign = 1.0 if M.PRIMARY[metric][1] else -1.0
    kw = {"groups": g_tr} if g_tr is not None else {}
    sizes, train, val = learning_curve(
        clone(best), X_tr, y_tr, train_sizes=list(CURVE_FRACTIONS), cv=cv, scoring=scoring,
        n_jobs=1, shuffle=False, **kw,
    )  # fmt: skip
    pts = [
        {"fraction": f, "n_train": int(s), "train_score": float(sign * t.mean()),
         "validation_score": float(sign * v.mean())}
        for f, s, t, v in zip(CURVE_FRACTIONS, sizes, train, val, strict=True)
    ]  # fmt: skip
    # "better" means up for most metrics and down for MAE / WAPE
    rise = sign * (pts[-1]["validation_score"] - pts[0]["validation_score"])
    tail = sign * (pts[-1]["validation_score"] - pts[-2]["validation_score"])
    if rise <= 0:
        verdict = "More data did not improve the validation score."
    elif tail > 0.25 * rise:
        verdict = "The score was still improving at the full size: more data would likely help."
    else:
        verdict = "The score had levelled off: more of the same data would add little."
    return {"metric": metric, "points": pts, "verdict": verdict}


def limitations(
    task: str, split: dict[str, Any], gate: dict[str, Any], segments: list[dict[str, Any]],
    unc: dict[str, Any] | None, calibration: dict[str, Any] | None, n_features: int,
) -> list[str]:  # fmt: skip
    out = []
    n_test = split.get("n_test")
    if n_test is not None and n_test < 300:
        out.append(f"The test set has only {n_test} rows, so the reported scores are rough.")
    if split.get("grouped"):
        out.append("Rows of the same entity were kept together in training and testing, so the "
                   "scores describe new entities, not new rows of known ones.")  # fmt: skip
    for c in gate.get("checks", []):
        if c["status"] == "warn":
            out.append(c["reason"])
    weak = [s for s in segments if s.get("weak")]
    if weak:
        names = ", ".join(f"{s['column']} = {s['value']}" for s in weak[:3])
        out.append(f"The model is clearly less accurate for some groups ({names}).")
    if task == "forecast":
        out.append("Forecasts are made one period at a time, feeding each prediction back in, so "
                   "errors grow with the horizon. Events the history does not show (holidays, "
                   "promotions, shocks) are not anticipated.")  # fmt: skip
    if (unc or {}).get("status") != "applied":
        out.append("No prediction interval is available for this model.")
    elif (unc.get("test_coverage") is not None) and unc["test_coverage"] < unc["coverage"] - 0.05:
        out.append(f"Prediction intervals covered {unc['test_coverage']:.0%} of the test rows "
                   f"vs {unc['coverage']:.0%} intended; treat them as optimistic.")  # fmt: skip
    if calibration and calibration.get("status") == "unavailable":
        out.append("Predicted probabilities could not be calibrated; read them as scores.")
    out.append("The model learned from past data only. If customers, prices or processes change, "
               "its accuracy will drift: watch the monitoring report.")  # fmt: skip
    out.append("It finds patterns, not causes: an important column is not necessarily what "
               "drives the outcome.")  # fmt: skip
    return out


def build_card(
    *, task: str, metric: str, seed: int, best, scoring, X_tr, y_tr, g_tr, cv, X_te, y_te,
    test: dict[str, Any], baseline: dict[str, Any], segments: list[dict[str, Any]],
    gate: dict[str, Any], split: dict[str, Any], unc: dict[str, Any] | None,
    calibration: dict[str, Any] | None, seconds_left: float,
) -> dict[str, Any]:  # fmt: skip
    """Never raises: a part that cannot be computed is reported as unavailable."""
    card: dict[str, Any] = {"version": 1, "task": task, "primary_metric": metric}
    t0 = time.monotonic()
    try:
        card["importances"] = _importances(best, X_te, y_te, scoring, seed)
    except Exception as exc:
        card["importances"] = {"status": "unavailable", "reason": type(exc).__name__}
    if len(X_tr) > CURVE_MAX_ROWS:
        card["learning_curve"] = {"status": "unavailable",
                                  "reason": f"skipped: over {CURVE_MAX_ROWS:,} rows"}  # fmt: skip
    elif seconds_left < 5 * max(time.monotonic() - t0, 1.0):
        card["learning_curve"] = {"status": "unavailable", "reason": "skipped: out of time"}
    else:
        try:
            card["learning_curve"] = _curve(best, X_tr, y_tr, g_tr, cv, scoring, metric)
        except Exception as exc:
            card["learning_curve"] = {"status": "unavailable", "reason": type(exc).__name__}
    card["baseline"] = {"model": _headline(test, metric), "baseline": _headline(baseline, metric),
                        "metric": metric}  # fmt: skip
    card["weak_segments"] = [s for s in segments if s.get("weak")]
    card["limitations"] = limitations(task, split, gate, segments, unc, calibration,
                                      X_tr.shape[1])  # fmt: skip
    return card


def forecast_card(
    *, metric: str, test: dict[str, Any], baseline: dict[str, Any], split: dict[str, Any],
    gate: dict[str, Any], unc: dict[str, Any] | None,
) -> dict[str, Any]:  # fmt: skip
    return {
        "version": 1, "task": "forecast", "primary_metric": metric,
        "importances": {"status": "unavailable",
                        "reason": "forecasts use the series' own lags, not other columns"},
        "learning_curve": {"status": "unavailable",
                           "reason": "not computed for forecasts"},
        "baseline": {"model": _headline(test, metric), "baseline": _headline(baseline, metric),
                     "metric": metric},
        "weak_segments": [],
        "limitations": limitations("forecast", split, gate, [], unc, None, 0),
    }  # fmt: skip


def _headline(metrics: dict[str, Any], metric: str) -> float | None:
    v = metrics.get(metric)
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else float(v)
