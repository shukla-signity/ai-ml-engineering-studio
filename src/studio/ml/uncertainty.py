"""How sure is a prediction: calibrated probabilities and conformal prediction intervals.

Everything here is fitted on *out-of-fold* predictions of the training rows (each row is
predicted by a model that never saw it), so the untouched test set stays untouched and can
be used afterwards to check the result honestly. The result is plain JSON stored next to the
model as ``uncertainty.json``; applying it never needs the training data.

* classification: a small monotone map from the model's probabilities to calibrated ones
  (Platt scaling for two classes, temperature scaling for more). It is used only when it
  lowers the Brier score on the out-of-fold rows.
* regression: split-conformal intervals from the out-of-fold absolute residuals, so that
  about ``COVERAGE`` of future rows should fall inside ``prediction +/- q``.
* forecast: the same idea, with one half-width per forecast step, from rolling-origin
  forecast errors on the history.

The guarantees need new rows to look like the training rows (exchangeability). When the data
drifts the intervals stop being trustworthy, which is what the monitoring phase watches for.
"""

import math
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

COVERAGE = 0.9
MIN_ROWS = 30  # fewer out-of-fold rows than this and nothing is fitted
EPS = 1e-6
TEMPERATURES = np.exp(np.linspace(np.log(0.25), np.log(4.0), 61))


def unavailable(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "reason": reason}


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1 - EPS)


def _logit(p: np.ndarray) -> np.ndarray:
    p = _clip(p)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def brier(y_idx: np.ndarray, proba: np.ndarray) -> float:
    """Multi-class Brier score (mean over rows of the summed squared error); for two classes
    this is twice the usual binary Brier score, so it is only compared with itself."""
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y_idx)), y_idx] = 1.0
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def apply_calibration(cal: dict[str, Any] | None, proba: np.ndarray) -> np.ndarray:
    """Calibrated probabilities (rows still sum to 1). A missing or unused calibration returns
    the input unchanged."""
    if not cal or cal.get("status") != "applied":
        return proba
    if cal["method"] == "platt":
        p = _sigmoid(cal["a"] * _logit(proba[:, 1]) + cal["b"])
        return np.column_stack([1 - p, p])
    logp = np.log(_clip(proba)) / cal["temperature"]
    logp -= logp.max(axis=1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(axis=1, keepdims=True)


def fit_calibration(
    y: np.ndarray,
    oof_proba: np.ndarray,
    classes: list[Any],
    test_y: np.ndarray | None = None,
    test_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """``y`` are labels, ``oof_proba`` has one column per class in ``classes`` order."""
    n, k = oof_proba.shape
    if n < MIN_ROWS:
        return unavailable(f"only {n} out-of-fold rows; need {MIN_ROWS} to calibrate")
    index = {c: i for i, c in enumerate(classes)}
    try:
        y_idx = np.array([index[v] for v in y])
    except KeyError:
        return unavailable("a label is not one of the model's classes")
    if len(set(y_idx.tolist())) < 2:
        return unavailable("the training rows contain a single class")

    if k == 2:
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(_logit(oof_proba[:, 1]).reshape(-1, 1), y_idx)
        params: dict[str, Any] = {
            "method": "platt", "a": float(lr.coef_[0][0]), "b": float(lr.intercept_[0]),
        }  # fmt: skip
    else:
        logp = np.log(_clip(oof_proba))

        def nll(t: float) -> float:
            z = logp / t
            z = z - z.max(axis=1, keepdims=True)
            lse = np.log(np.exp(z).sum(axis=1))
            return float(-(z[np.arange(n), y_idx] - lse).mean())

        params = {"method": "temperature", "temperature": float(min(TEMPERATURES, key=nll))}

    trial = {"status": "applied", **params}
    before = brier(y_idx, oof_proba)
    after = brier(y_idx, apply_calibration(trial, oof_proba))
    out: dict[str, Any] = {"classes": list(classes), "brier_oof_before": before,
                           "brier_oof_after": after}  # fmt: skip
    if after < before * 0.99:  # at least 1% better, or it is noise
        out.update(trial)
        out["reason"] = "calibration lowered the Brier score on out-of-fold predictions"
    else:
        out.update({"status": "not_needed", **params,
                    "reason": "probabilities were already well calibrated"})  # fmt: skip
    if test_y is not None and test_proba is not None and len(test_y):
        try:
            t_idx = np.array([index[v] for v in test_y])
            out["brier_test_before"] = brier(t_idx, test_proba)
            out["brier_test_after"] = brier(t_idx, apply_calibration(out, test_proba))
        except KeyError:
            pass
    return out


def conformal_quantile(abs_errors: np.ndarray, coverage: float = COVERAGE) -> float:
    """The finite-sample split-conformal quantile: the ceil((n+1)*coverage)-th smallest error."""
    e = np.sort(np.asarray(abs_errors, dtype=float))
    e = e[np.isfinite(e)]
    n = len(e)
    if n == 0:
        raise ValueError("no errors to calibrate on")
    rank = min(n, math.ceil((n + 1) * coverage))
    return float(e[rank - 1])


def fit_interval(
    y: np.ndarray,
    oof_pred: np.ndarray,
    test_y: np.ndarray | None = None,
    test_pred: np.ndarray | None = None,
) -> dict[str, Any]:
    """Regression: symmetric intervals ``pred +/- q`` from out-of-fold absolute residuals."""
    y, pred = np.asarray(y, dtype=float), np.asarray(oof_pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred)
    if ok.sum() < MIN_ROWS:
        return unavailable(f"only {int(ok.sum())} out-of-fold rows; need {MIN_ROWS}")
    q = conformal_quantile(np.abs(y[ok] - pred[ok]))
    out: dict[str, Any] = {
        "status": "applied", "method": "split-conformal on out-of-fold residuals",
        "coverage": COVERAGE, "q": q, "n": int(ok.sum()),
        "non_negative": bool((y[ok] >= 0).all()),
    }  # fmt: skip
    if test_y is not None and test_pred is not None and len(test_y):
        t, p = np.asarray(test_y, dtype=float), np.asarray(test_pred, dtype=float)
        out["test_coverage"] = float((np.abs(t - p) <= q).mean())
        out["test_n"] = int(len(t))
    return out


def apply_interval(unc: dict[str, Any] | None, pred: np.ndarray) -> list[dict[str, Any]] | None:
    """One ``{lower, upper, coverage}`` per prediction, or None when there is no interval."""
    if not unc or unc.get("status") != "applied" or "q" not in unc:
        return None
    q = unc["q"]
    lo, hi = pred - q, pred + q
    if unc.get("non_negative"):
        lo = np.maximum(lo, 0.0)
    return [{"lower": float(a), "upper": float(b), "coverage": unc["coverage"]}
            for a, b in zip(lo, hi, strict=True)]  # fmt: skip


def fit_forecast_interval(
    errors_by_step: dict[int, list[float]],
    horizon: int,
    non_negative: bool,
    test_actual: np.ndarray | None = None,
    test_pred: np.ndarray | None = None,
    test_step: np.ndarray | None = None,
) -> dict[str, Any]:
    """Per-step half-widths from rolling-origin absolute errors. A step with too few errors
    borrows the pooled quantile; the widths never shrink as the horizon grows."""
    pooled = [e for v in errors_by_step.values() for e in v]
    if len(pooled) < MIN_ROWS:
        return unavailable(f"only {len(pooled)} back-test errors; need {MIN_ROWS}")
    pooled_q = conformal_quantile(np.array(pooled))
    widths, borrowed = [], []
    for h in range(1, horizon + 1):
        errs = errors_by_step.get(h, [])
        if len(errs) >= 10:
            widths.append(conformal_quantile(np.array(errs)))
        else:
            widths.append(pooled_q)
            borrowed.append(h)
    widths = np.maximum.accumulate(widths).tolist()
    out: dict[str, Any] = {
        "status": "applied", "method": "conformal on rolling-origin back-test errors",
        "coverage": COVERAGE, "q_by_step": widths, "n": len(pooled),
        "non_negative": non_negative, "pooled_steps": borrowed,
    }  # fmt: skip
    if test_actual is not None and test_pred is not None and test_step is not None:
        q = np.array([widths[min(int(s), horizon) - 1] for s in test_step])
        out["test_coverage"] = float((np.abs(test_actual - test_pred) <= q).mean())
        out["test_n"] = int(len(test_actual))
    return out


def apply_forecast_interval(unc: dict[str, Any] | None, pred, step) -> list[dict[str, Any]] | None:
    if not unc or unc.get("status") != "applied" or "q_by_step" not in unc:
        return None
    widths = unc["q_by_step"]
    q = np.array([widths[min(int(s), len(widths)) - 1] for s in step])
    pred = np.asarray(pred, dtype=float)
    lo, hi = pred - q, pred + q
    if unc.get("non_negative"):
        lo = np.maximum(lo, 0.0)
    return [{"lower": float(a), "upper": float(b), "coverage": unc["coverage"]}
            for a, b in zip(lo, hi, strict=True)]  # fmt: skip
