"""Why did the model say that: per-prediction contributions of each input column.

* LightGBM: exact TreeSHAP values from the booster's own ``pred_contrib``.
* Logistic / Ridge regression: coefficient times how far the (scaled) value is from the
  training average.
* Everything else (forests, single trees, baselines): not explained, and the response says so.

Contributions are in the model's raw units (log-odds for classification, the target's units
for regression), before any probability calibration. They are summed per *input column*, so a
one-hot category or a date is one line, not many.
"""

from typing import Any

import numpy as np
import pandas as pd

MAX_ROWS = 100


def _owner(name: str, inputs: list[str]) -> str:
    """Which input column a transformed feature name came from."""
    best = ""
    for c in inputs:
        if (name == c or name == f"missingindicator_{c}" or name.startswith(f"{c}_")) and len(
            c
        ) > len(best):
            best = c
    return best or name


def method_for(pipe: Any) -> str | None:
    est = pipe[-1]
    kind = type(est).__name__
    if kind in ("LGBMClassifier", "LGBMRegressor"):
        return "treeshap"
    if hasattr(est, "coef_"):
        return "linear"
    return None


def explain(
    pipe: Any,
    rows: pd.DataFrame,
    inputs: list[str],
    *,
    classes: list[Any] | None,
    predicted: np.ndarray,
    transformed_mean: list[float] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """-> ``{"status": "available", method, unit, explanations: [one per row]}`` or
    ``{"status": "unavailable", reason}``."""
    method = method_for(pipe)
    if method is None:
        return {"status": "unavailable",
                "reason": "this kind of model cannot be explained per prediction"}  # fmt: skip
    rows = rows.iloc[:MAX_ROWS]
    try:
        Xt = pipe[:-1].transform(rows)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        names = list(pipe[:-1].get_feature_names_out())
    except Exception as exc:
        return {"status": "unavailable", "reason": f"could not read the model's features "
                f"({type(exc).__name__})"}  # fmt: skip
    est = pipe[-1]
    n, f = Xt.shape
    k = len(classes) if classes else 1
    if method == "treeshap":
        raw = np.asarray(est.booster_.predict(Xt, pred_contrib=True))
        per_class = raw.reshape(n, k, f + 1) if k > 2 else raw.reshape(n, 1, f + 1)
        pick = (
            np.array([classes.index(p) for p in predicted[:n]]) if k > 2 else np.zeros(n, dtype=int)
        )
        contrib = per_class[np.arange(n), pick, :f]
        base = per_class[np.arange(n), pick, f]
    else:
        if transformed_mean is None or len(transformed_mean) != f:
            return {"status": "unavailable", "reason": "the training averages needed to explain "
                    "this model were not saved"}  # fmt: skip
        coef = np.asarray(est.coef_)
        coef = coef.reshape(1, -1) if coef.ndim == 1 else coef
        mean_scaled = np.asarray(transformed_mean)  # saved from the same (already scaled) output
        Xs = Xt
        pick = (
            np.array([classes.index(p) for p in predicted[:n]])
            if classes and k > 2
            else np.zeros(n, dtype=int)
        )
        w = coef[pick] if coef.shape[0] > 1 else np.repeat(coef, n, axis=0)
        contrib = w * (Xs - mean_scaled)
        base = (
            np.full(n, float(np.atleast_1d(est.intercept_)[0]))
            if coef.shape[0] == 1
            else np.atleast_1d(est.intercept_)[pick]
        ) + (w * mean_scaled).sum(axis=1)

    owners = [_owner(nm, inputs) for nm in names]
    uniq = list(dict.fromkeys(owners))
    out = []
    for i in range(n):
        by_col = {u: 0.0 for u in uniq}
        for j, o in enumerate(owners):
            by_col[o] += float(contrib[i, j])
        ranked = sorted(by_col.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        top = []
        for col, val in ranked:
            shown = rows.iloc[i][col] if col in rows.columns else None
            top.append({"feature": col, "value": None if pd.isna(shown) else _plain(shown),
                        "contribution": round(val, 6)})  # fmt: skip
        out.append({"base": round(float(base[i]), 6), "top": top})
    unit = "log-odds" if classes else "target units"
    return {"status": "available", "method": method, "unit": unit, "explanations": out,
            "note": "measured before probability calibration"
            if classes else "contributions plus the base value make up the prediction"}  # fmt: skip


def _plain(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v
