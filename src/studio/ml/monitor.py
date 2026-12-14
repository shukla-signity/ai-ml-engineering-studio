"""Compare what a model sees in production with what it was trained on.

``analyze`` is a pure function: reference summary + logged predictions in, a report and a list
of findings out. It never touches the database, so the rules are easy to test. A finding becomes
an alert only in ``studio.monitoring``.

What it checks, per model:
* input drift: population stability index (PSI) of every feature against the training data;
* prediction shift: the same index on the model's own outputs;
* input quality: share of missing and unreadable values compared with training;
* live error: once true outcomes (actuals) have been recorded for logged predictions.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from studio.ml.reference import column_psi, input_rates, psi, ref_shares, shares


@dataclass(frozen=True)
class Thresholds:
    psi_warn: float = 0.10
    psi_drift: float = 0.25
    min_rows: int = 100
    min_actuals: int = 30
    missing_increase: float = 0.10  # absolute rise in a column's missing share
    invalid_rate: float = 0.05
    error_ratio_warn: float = 1.5  # live error / test error (MAE, WAPE)
    error_ratio_critical: float = 2.0
    accuracy_drop_warn: float = 0.10
    accuracy_drop_critical: float = 0.20


def _level(value: float, warn: float, high: float) -> str:
    return "high" if value >= high else "moderate" if value >= warn else "stable"


def _served(task: str, preds: list[dict[str, Any]]) -> pd.Series:
    """The monitored number or label of each logged prediction."""
    if task == "multiclass":
        return pd.Series([p.get("label") for p in preds], dtype=object)
    if task == "binary":
        return pd.Series([p.get("probability") for p in preds], dtype=float)
    return pd.Series([p.get("value") for p in preds], dtype=float)


def _finding(kind, key, severity, message, details=None) -> dict[str, Any]:
    return {"kind": kind, "key": key, "severity": severity, "message": message,
            "details": details or {}}  # fmt: skip


def analyze(
    reference: dict[str, Any] | None,
    meta: dict[str, Any],
    logged: list[dict[str, Any]],
    th: Thresholds,
) -> dict[str, Any]:
    """``logged``: dicts with ``features``, ``prediction`` and ``actual`` (None when unknown).
    Returns ``{status, drift, report, findings}``."""
    task = meta.get("task_type") or "regression"
    n = len(logged)
    actual_rows = [r for r in logged if r.get("actual") is not None]
    base = {"n_rows": n, "n_actuals": len(actual_rows)}
    if n < th.min_rows:
        return {"status": "insufficient_data", "drift": None, "findings": [],
                "report": {**base, "needed": th.min_rows,
                           "message": f"{n} logged predictions; at least {th.min_rows} are "
                           "needed to compare with training data"}}  # fmt: skip

    findings: list[dict[str, Any]] = []
    report: dict[str, Any] = dict(base)
    drift: bool | None = None
    usable = reference and reference.get("columns") is not None and task != "forecast"

    if usable:
        frame = pd.DataFrame([r["features"] for r in logged])
        feats = []
        for col, spec in reference["columns"].items():
            raw = frame[col] if col in frame else pd.Series([None] * n, dtype=object)
            p = column_psi(spec, raw)
            rates = input_rates(spec, raw)
            row = {"feature": col, "psi": p, "level": None if p is None else
                   _level(p, th.psi_warn, th.psi_drift), **rates,
                   "reference_missing_rate": spec["missing_rate"]}  # fmt: skip
            feats.append(row)
            if p is not None and p >= th.psi_warn:
                sev = "critical" if p >= th.psi_drift else "warning"
                findings.append(_finding(
                    "drift", col, sev,
                    f"{col}: values look different from training (PSI {p:.2f}).",
                    {"psi": p, "threshold": th.psi_drift}))  # fmt: skip
            rise = rates["missing_rate"] - spec["missing_rate"]
            if rise >= th.missing_increase:
                findings.append(_finding(
                    "input_quality", f"{col}:missing", "warning",
                    f"{col}: {rates['missing_rate']:.0%} of values are missing, "
                    f"against {spec['missing_rate']:.0%} in training.",
                    {"missing_rate": rates["missing_rate"],
                     "reference": spec["missing_rate"]}))  # fmt: skip
            if rates["invalid_rate"] >= th.invalid_rate:
                findings.append(_finding(
                    "input_quality", f"{col}:invalid", "warning",
                    f"{col}: {rates['invalid_rate']:.0%} of values cannot be read as numbers.",
                    {"invalid_rate": rates["invalid_rate"]}))  # fmt: skip
        feats.sort(key=lambda r: -(r["psi"] or 0.0))
        report["features"] = feats
        drift = any(f["psi"] is not None and f["psi"] >= th.psi_drift for f in feats)

        pref = reference.get("prediction")
        if pref:
            served = _served(task, [r["prediction"] for r in logged])
            got = shares(pref, served)
            if got is not None:
                p = psi(ref_shares(pref), got[0])
                report["prediction_shift"] = {"psi": p, "level": _level(p, th.psi_warn,
                                                                         th.psi_drift)}  # fmt: skip
                if p >= th.psi_warn:
                    findings.append(_finding(
                        "prediction_shift", "", "critical" if p >= th.psi_drift else "warning",
                        f"The model's own outputs have shifted from training (PSI {p:.2f}).",
                        {"psi": p}))  # fmt: skip
    else:
        report["features"] = []
        report["note"] = "no feature reference for this model; only live error is monitored"

    perf = _performance(task, meta, actual_rows, th)
    if perf is not None:
        report["performance"] = perf
        if perf["level"] != "stable":
            findings.append(_finding("performance", "", "critical" if perf["level"] == "high"
                                     else "warning", perf["message"], perf))  # fmt: skip
    elif actual_rows:
        report["performance"] = {"status": "insufficient_data", "n": len(actual_rows),
                                 "needed": th.min_actuals}  # fmt: skip

    critical = any(f["severity"] == "critical" for f in findings)
    if drift or critical:
        findings.append(_finding(
            "retrain_recommended", "", "warning",
            "Live data or accuracy has moved away from training. Consider retraining on newer "
            "data. Nothing is retrained or promoted automatically.",
            {"drift": bool(drift)}))  # fmt: skip
    return {"status": "ok", "drift": drift, "report": report, "findings": findings}


def _performance(task, meta, rows, th: Thresholds) -> dict[str, Any] | None:
    if len(rows) < th.min_actuals:
        return None
    ref = meta.get("metrics") or {}
    if task in ("binary", "multiclass"):
        hit = [str(r["prediction"].get("label")) == str(r["actual"]) for r in rows]
        live, base = float(np.mean(hit)), ref.get("accuracy")
        if base is None:
            return None
        drop = base - live
        level = _level(drop, th.accuracy_drop_warn, th.accuracy_drop_critical)
        msg = f"Live accuracy is {live:.0%} on {len(rows)} outcomes, against {base:.0%} in testing."
        return {"metric": "accuracy", "live": live, "reference": base, "change": -drop,
                "n": len(rows), "level": level, "message": msg}  # fmt: skip
    try:
        act = np.array([float(r["actual"]) for r in rows])
        pred = np.array([float(r["prediction"]["value"]) for r in rows])
    except (TypeError, ValueError, KeyError):
        return None
    if task == "forecast":
        name, base = "wape", ref.get("wape")
        denom = float(np.abs(act).sum())
        live = float(np.abs(act - pred).sum() / denom) if denom else float("inf")
    else:
        name, base = "mae", ref.get("mae")
        live = float(np.abs(act - pred).mean())
    if not base:
        return None
    ratio = live / base
    level = _level(ratio, th.error_ratio_warn, th.error_ratio_critical)
    msg = (f"Live {name.upper()} is {live:.3g} on {len(rows)} outcomes, {ratio:.1f}x the "
           f"{base:.3g} measured in testing.")  # fmt: skip
    return {"metric": name, "live": live, "reference": base, "ratio": ratio, "n": len(rows),
            "level": level, "message": msg}  # fmt: skip
