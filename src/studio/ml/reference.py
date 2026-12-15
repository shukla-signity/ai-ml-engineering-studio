"""What the training data looked like, kept so live inputs can be compared with it.

``build_reference`` summarises each input column (and the model's own predictions) of the
training rows into plain JSON, stored as ``reference.json`` next to the model. Two things use
it: ``input_warnings`` at predict time (an input outside anything seen in training) and the
monitor job (population stability index per feature, missing and invalid rates).

Only summaries are stored: bin edges and shares, never the rows themselves.
"""

from typing import Any

import numpy as np
import pandas as pd

from studio.ml.features.tabular import _NONNUM, FeatureConfig

BINS = 10
TOP_VALUES = 20
# A bin that is empty on one side would otherwise count for almost infinity. With a few hundred
# live rows a share below half a percent cannot be told from zero, so shares are floored there.
PSI_FLOOR = 0.005
MAX_WARNINGS = 50


def coerce_numeric(raw: pd.Series, text: bool = False) -> pd.Series:
    """Numbers as floats. ``text`` columns hold numbers written as text ("$1,200", "12%")."""
    if text:
        raw = raw.astype("string").str.replace(_NONNUM, "", regex=True)
    return pd.to_numeric(raw, errors="coerce")


def _numeric_ref(values: pd.Series, missing_rate: float, text: bool) -> dict[str, Any]:
    v = values.dropna().to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"kind": "numeric", "text": text, "edges": [], "props": [1.0], "min": None,
                "max": None, "missing_rate": missing_rate}  # fmt: skip
    edges = np.unique(np.quantile(v, np.linspace(0, 1, BINS + 1)[1:-1]))
    props = np.bincount(np.searchsorted(edges, v, side="left"), minlength=len(edges) + 1) / len(v)
    return {"kind": "numeric", "text": text, "edges": edges.tolist(), "props": props.tolist(),
            "min": float(v.min()), "max": float(v.max()), "missing_rate": missing_rate}  # fmt: skip


def _categorical_ref(raw: pd.Series, missing_rate: float) -> dict[str, Any]:
    s = raw.dropna().astype(str)
    counts = s.value_counts(normalize=True)
    top = counts.iloc[:TOP_VALUES]
    return {
        "kind": "categorical",
        "values": {str(k): float(v) for k, v in top.items()},
        "other": float(max(0.0, 1.0 - top.sum())),
        "complete": bool(len(counts) <= TOP_VALUES),
        "missing_rate": missing_rate,
    }  # fmt: skip


def build_reference(
    X: pd.DataFrame,
    cfg: FeatureConfig,
    *,
    task: str,
    served: np.ndarray,
    classes: list[Any] | None,
    pipeline: Any = None,
) -> dict[str, Any]:
    """``served`` is what the model returns for the training rows' out-of-fold predictions:
    numbers for regression, the positive-class probability for two classes, labels otherwise."""
    cols: dict[str, Any] = {}
    for name in [*cfg.numeric, *cfg.numeric_text]:
        raw = X[name]
        text = name in cfg.numeric_text
        cols[name] = _numeric_ref(coerce_numeric(raw, text), float(raw.isna().mean()), text)
    for name in cfg.dates:
        cols[name] = {"kind": "date", "missing_rate": float(X[name].isna().mean())}
    for name in [*cfg.onehot, *cfg.target_encoded]:
        cols[name] = _categorical_ref(X[name], float(X[name].isna().mean()))

    if task == "multiclass":
        pred = _categorical_ref(pd.Series(served), 0.0)
    else:
        pred = _numeric_ref(pd.Series(served, dtype=float), 0.0, False)
    out: dict[str, Any] = {"version": 1, "n": int(len(X)), "columns": cols, "prediction": pred,
                           "task": task, "classes": classes}  # fmt: skip
    means = _linear_means(pipeline, X)
    if means is not None:
        out["transformed_mean"] = means
    return out


def _linear_means(pipeline: Any, X: pd.DataFrame) -> list[float] | None:
    """Mean of each transformed feature over the training rows, kept only for linear models:
    their per-prediction explanation measures how far a row is from the average row."""
    try:
        est = pipeline[-1]
        if not hasattr(est, "coef_"):
            return None
        Xt = pipeline[:-1].transform(X)
        return np.asarray(Xt.mean(axis=0)).ravel().astype(float).tolist()
    except Exception:
        return None


# ---- comparing live data with the reference ---------------------------------------


def psi(ref_props: list[float], cur_props: list[float]) -> float:
    """Population stability index between two share vectors over the same bins. Common
    reading: under 0.1 stable, 0.1 to 0.25 some shift, over 0.25 a clear shift."""
    r = np.maximum(np.asarray(ref_props, dtype=float), PSI_FLOOR)
    c = np.maximum(np.asarray(cur_props, dtype=float), PSI_FLOOR)
    return float(((c - r) * np.log(c / r)).sum())


def shares(ref: dict[str, Any], raw: pd.Series) -> tuple[list[float], int] | None:
    """The live values' share per reference bin, and how many values were usable.
    None when there is nothing to compare (a date column, or no usable value)."""
    if ref["kind"] == "numeric":
        v = coerce_numeric(raw, ref.get("text", False)).dropna().to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            return None
        idx = np.searchsorted(np.asarray(ref["edges"]), v, side="left")
        return (np.bincount(idx, minlength=len(ref["edges"]) + 1) / len(v)).tolist(), len(v)
    if ref["kind"] == "categorical":
        s = raw.dropna().astype(str)
        if s.empty:
            return None
        known = list(ref["values"])
        counts = s.value_counts()
        vec = [float(counts.get(k, 0)) for k in known]
        vec.append(float(len(s) - sum(vec)))
        return (np.asarray(vec) / len(s)).tolist(), len(s)
    return None


def ref_shares(ref: dict[str, Any]) -> list[float]:
    if ref["kind"] == "numeric":
        return ref["props"]
    return [*ref["values"].values(), ref["other"]]


def column_psi(ref: dict[str, Any], raw: pd.Series) -> float | None:
    got = shares(ref, raw)
    return None if got is None else psi(ref_shares(ref), got[0])


def input_rates(ref: dict[str, Any], raw: pd.Series) -> dict[str, float]:
    """Share of live values that are missing, and of the present ones that cannot be read
    as the column's type (text in a number column)."""
    n = max(len(raw), 1)
    missing = raw.isna()
    out = {"missing_rate": float(missing.mean()) if len(raw) else 0.0, "invalid_rate": 0.0}
    if ref["kind"] == "numeric":
        bad = ~missing & coerce_numeric(raw, ref.get("text", False)).isna()
        out["invalid_rate"] = float(bad.sum() / n)
    return out


def input_warnings(
    ref: dict[str, Any], rows: pd.DataFrame, features: list[str], provided: set[str]
) -> list[dict[str, Any]]:
    """Plain-language problems with the inputs of one predict call. ``rows`` has exactly the
    model's feature columns (absent ones are all-missing); ``provided`` are the columns the
    caller actually sent."""
    out: list[dict[str, Any]] = []
    absent = [c for c in features if c not in provided]
    if absent:
        out.append({"code": "missing_feature", "row": None, "column": None,
                    "message": "these model inputs were not sent and were filled in with "
                    f"typical values: {', '.join(absent)}"})  # fmt: skip
    for col in features:
        spec = ref["columns"].get(col)
        if spec is None or col in absent:
            continue
        raw = rows[col]
        if spec["kind"] == "numeric":
            num = coerce_numeric(raw, spec.get("text", False))
            bad = raw.notna() & num.isna()
            for i in np.flatnonzero(bad.to_numpy())[:MAX_WARNINGS]:
                out.append({"code": "invalid_value", "row": int(i), "column": col,
                            "message": f"{col}: {raw.iloc[i]!r} is not a number and was treated "
                            "as missing"})  # fmt: skip
            lo, hi = spec.get("min"), spec.get("max")
            if lo is not None:
                far = num.notna() & ((num < lo) | (num > hi))
                for i in np.flatnonzero(far.to_numpy())[:MAX_WARNINGS]:
                    out.append({"code": "out_of_range", "row": int(i), "column": col,
                                "message": f"{col}={num.iloc[i]:g} is outside the training range "
                                f"{lo:g} to {hi:g}: an extrapolation"})  # fmt: skip
        elif spec["kind"] == "categorical" and spec.get("complete"):
            s = raw.dropna().astype(str)
            unseen = s[~s.isin(list(spec["values"]))]
            for i, v in list(unseen.items())[:MAX_WARNINGS]:
                out.append({"code": "unseen_category", "row": int(i), "column": col,
                            "message": f"{col}={v!r} was never seen in training"})  # fmt: skip
    return out[: MAX_WARNINGS * 2]
