"""Forecast features. Every feature for period t uses only periods before t.

``resample_series`` turns raw rows into one regular series per ``series_id``.
``supervised_frame`` builds the training table for one step ahead of the horizon (the
"direct" strategy: one model per step), and ``recursive_forecast`` the alternative.
"""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from studio.ml.features.dates import parse_dates

PANDAS_FREQ = {"D": "D", "W": "W-SUN", "M": "MS"}
DEFAULT_LAGS = {"D": (1, 2, 7, 14, 28), "W": (1, 2, 4, 52), "M": (1, 2, 3, 12)}
DEFAULT_WINDOWS = {"D": (7, 28), "W": (4, 13), "M": (3, 6)}
SERIES = "series"


def resample_series(
    df: pd.DataFrame,
    time_column: str,
    value_column: str,
    freq: str,
    series_id: str | None = None,
    covariates: Sequence[str] = (),
    fill_value: float = 0.0,
) -> pd.DataFrame:
    """Columns ``series, ds, y`` (+ covariates as period means), no gaps. Missing periods
    are filled with ``fill_value`` (0: no sales rows means no sales)."""
    ts = parse_dates(df[time_column])
    data = df.assign(ds=ts).dropna(subset=["ds"])
    data[SERIES] = data[series_id].astype(str) if series_id else "all"
    data["y"] = pd.to_numeric(data[value_column], errors="coerce")
    data = data.dropna(subset=["y"])
    if data.empty:
        raise ValueError("no rows with both a date and a numeric value")
    pf = PANDAS_FREQ[freq]
    out = []
    for sid, g in data.groupby(SERIES, sort=True):
        agg = {"y": "sum", **{c: "mean" for c in covariates}}
        g = g.set_index("ds").resample(pf).agg(agg)
        g["y"] = g["y"].fillna(fill_value)
        g[list(covariates)] = g[list(covariates)].ffill()
        g[SERIES] = sid
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)[[SERIES, "ds", "y", *covariates]]


def _calendar(ds: pd.Series, freq: str) -> pd.DataFrame:
    cal = pd.DataFrame({"month": ds.dt.month, "quarter": ds.dt.quarter})
    if freq == "D":
        cal["dayofweek"] = ds.dt.day_of_week
        cal["dayofmonth"] = ds.dt.day
    if freq in ("D", "W"):
        cal["weekofyear"] = ds.dt.isocalendar().week.astype(int)
    return cal


def lag_features(
    frame: pd.DataFrame,
    freq: str,
    lags: Sequence[int] | None = None,
    windows: Sequence[int] | None = None,
    covariates: Sequence[str] = (),
) -> pd.DataFrame:
    """Features for each (series, ds). Lags and rolling stats are shifted by one period,
    so the row for period t never sees y[t]. Covariates (price, discount) are used as they
    are in period t: they must be known in advance, which the caller must make sure of."""
    lags = tuple(lags or DEFAULT_LAGS[freq])
    windows = tuple(windows or DEFAULT_WINDOWS[freq])
    frame = frame.sort_values([SERIES, "ds"]).reset_index(drop=True)
    g = frame.groupby(SERIES, sort=False)["y"]
    feats = {f"lag_{k}": g.shift(k) for k in lags}
    past = g.shift(1)
    for w in windows:
        roll = past.groupby(frame[SERIES], sort=False).rolling(w, min_periods=1)
        feats[f"roll_mean_{w}"] = roll.mean().reset_index(level=0, drop=True)
        feats[f"roll_std_{w}"] = roll.std().reset_index(level=0, drop=True)
    out = pd.concat(
        [frame[[SERIES, "ds"]], pd.DataFrame(feats), _calendar(frame["ds"], freq)], axis=1
    )
    for c in covariates:
        out[c] = frame[c]
    return out


def supervised_frame(
    frame: pd.DataFrame, freq: str, step: int = 1, **kw
) -> tuple[pd.DataFrame, pd.Series]:
    """(X, y) where row i holds features known at period t and y is the value ``step``
    periods later (``step`` 1 = next period). ``X['target_ds']`` is the label's period and is
    always later than ``X['ds']``. Rows whose label doesn't exist are dropped."""
    X = lag_features(frame, freq, **kw)
    y = frame.sort_values([SERIES, "ds"]).reset_index(drop=True).groupby(SERIES, sort=False)["y"]
    X["target_ds"] = X.groupby(SERIES, sort=False)["ds"].shift(-step)
    label = y.shift(-step)
    keep = label.notna()
    return X[keep].reset_index(drop=True), label[keep].reset_index(drop=True)


def recursive_forecast(
    predict: Callable[[pd.DataFrame], np.ndarray],
    history: pd.DataFrame,
    freq: str,
    steps: int,
    feature_columns: Sequence[str],
    **kw,
) -> pd.DataFrame:
    """Predict ``steps`` periods ahead, feeding each prediction back in as history.
    ``predict`` maps a feature frame (``feature_columns``) to predictions."""
    pf = PANDAS_FREQ[freq]
    frame = history[[SERIES, "ds", "y"]].copy()
    out = []
    for _ in range(steps):
        nxt = []
        for sid, g in frame.groupby(SERIES, sort=False):
            nxt.append(
                {
                    SERIES: sid,
                    "ds": g["ds"].max() + pd.tseries.frequencies.to_offset(pf),
                    "y": np.nan,
                }
            )
        probe = pd.concat([frame, pd.DataFrame(nxt)], ignore_index=True)
        feats = lag_features(probe, freq, **kw)
        new = feats.merge(pd.DataFrame(nxt)[[SERIES, "ds"]], on=[SERIES, "ds"])
        new["y"] = np.asarray(predict(new[list(feature_columns)]), dtype=float)
        out.append(new[[SERIES, "ds", "y"]])
        frame = pd.concat([frame, new[[SERIES, "ds", "y"]]], ignore_index=True)
    return pd.concat(out, ignore_index=True)
