"""Descriptive statistics, outlier detection and the population stability index."""

import math
from typing import Any

import numpy as np
import polars as pl

from studio.quality.config import Thresholds

_EPS = 1e-4  # floor for a bin's share, so an empty bin doesn't make the PSI infinite


def value_counts(s: pl.Series) -> list[tuple[Any, int]]:
    """(value, count) pairs, most common first, nulls excluded. The series is renamed
    first so a column called 'len' or 'count' can't collide with the result columns."""
    counts = (
        s.drop_nulls()
        .to_frame("v")
        .group_by("v")
        .len("n")
        .sort(["n", "v"], descending=[True, False])
    )
    return list(zip(counts["v"].to_list(), counts["n"].to_list(), strict=True))


def _num(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def numeric_summary(s: pl.Series) -> dict[str, Any]:
    v = s.drop_nulls().cast(pl.Float64)
    v = v.filter(v.is_finite())
    if v.len() == 0:
        return {}
    return {
        "mean": _num(v.mean()),
        "std": _num(v.std()),
        "min": _num(v.min()),
        "p25": _num(v.quantile(0.25, "linear")),
        "median": _num(v.median()),
        "p75": _num(v.quantile(0.75, "linear")),
        "max": _num(v.max()),
        "skew": _num(v.skew()) if v.len() > 2 else None,
    }


def top_values(s: pl.Series, k: int = 5, max_chars: int = 60) -> list[dict[str, Any]]:
    total = s.len() - s.null_count()
    out = []
    for value, n in value_counts(s)[:k]:
        out.append({"value": str(value)[:max_chars], "count": n, "share": round(n / total, 4)})
    return out


def outliers(s: pl.Series, t: Thresholds) -> dict[str, Any] | None:
    """How many values lie outside the IQR fences (Q1 - k*IQR, Q3 + k*IQR). None when the
    IQR is zero: then at least half the values are identical, so the spikes are the data,
    not errors, and there is no meaningful "usual range"."""
    v = s.drop_nulls().cast(pl.Float64)
    v = v.filter(v.is_finite())
    n = v.len()
    if n < 4:
        return None
    q1, q3 = v.quantile(0.25, "linear"), v.quantile(0.75, "linear")
    iqr = q3 - q1
    if not iqr > 0:
        return None
    lo, hi = q1 - t.iqr_k * iqr, q3 + t.iqr_k * iqr
    count = int(((v < lo) | (v > hi)).sum())
    return {"count": count, "pct": round(100 * count / n, 2), "lower": _num(lo), "upper": _num(hi)}


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two distributions given as bin counts."""
    e = np.clip(expected / expected.sum(), _EPS, None)
    a = np.clip(actual / actual.sum(), _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _numeric_bins(
    overall: pl.Series, recent: pl.Series, bins: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Bin counts of both parts using quantile edges of the overall data; missing values
    form their own bin (a rising share of missing values is a real shift)."""
    o = overall.cast(pl.Float64).to_numpy()
    r = recent.cast(pl.Float64).to_numpy()
    o_ok = o[np.isfinite(o)]
    if o_ok.size == 0:
        return None
    edges = np.unique(np.quantile(o_ok, np.linspace(0, 1, bins + 1)[1:-1]))

    def counts(x: np.ndarray) -> np.ndarray:
        ok = np.isfinite(x)
        idx = np.searchsorted(edges, x[ok], side="right")
        c = np.bincount(idx, minlength=len(edges) + 1).astype(float)
        return np.append(c, float((~ok).sum()))

    oc, rc = counts(o), counts(r)
    return (oc, rc) if len(edges) or oc[-1] else None


def _category_bins(overall: pl.Series, recent: pl.Series) -> tuple[np.ndarray, np.ndarray] | None:
    o, r = dict(value_counts(overall)), dict(value_counts(recent))
    if not o:
        return None
    cats = list(o)
    oc = np.array([o[c] for c in cats] + [overall.null_count()], dtype=float)
    rc = np.array([r.get(c, 0) for c in cats] + [recent.null_count()], dtype=float)
    return oc, rc


def shift_psi(overall: pl.Series, recent: pl.Series, numeric: bool, t: Thresholds) -> float | None:
    bins = (
        _numeric_bins(overall, recent, t.psi_bins) if numeric else _category_bins(overall, recent)
    )
    if bins is None or bins[1].sum() == 0:
        return None
    # Bins empty in both parts say nothing; drop them so they can't dilute the result.
    keep = (bins[0] + bins[1]) > 0
    if keep.sum() < 2:
        return 0.0
    return psi(bins[0][keep], bins[1][keep])
