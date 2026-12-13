"""The object saved for a forecasting experiment. It is importable from here so a stored
model can be loaded later; keep the class name and fields stable."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from studio.ml.features.forecast import (
    PANDAS_FREQ,
    SERIES,
    lag_features,
    recursive_forecast,
)

SEASON = {"D": 7, "W": 52, "M": 12}
FEATURE_DROP = (SERIES, "ds", "target_ds")


def feature_columns(frame: pd.DataFrame, freq: str) -> list[str]:
    probe = lag_features(frame, freq)
    return [c for c in probe.columns if c not in FEATURE_DROP]


def baseline_forecast(history: pd.DataFrame, freq: str, steps: int, seasonal: bool) -> pd.DataFrame:
    """Repeat the last value (naive) or the last full season (seasonal naive)."""
    m = SEASON[freq]
    off = pd.tseries.frequencies.to_offset(PANDAS_FREQ[freq])
    rows = []
    for sid, g in history.sort_values("ds").groupby(SERIES, sort=True):
        vals = g["y"].to_numpy()
        last = g["ds"].iloc[-1]
        for h in range(1, steps + 1):
            use_season = seasonal and len(vals) >= m
            v = vals[-m + ((h - 1) % m)] if use_season else vals[-1]
            rows.append({SERIES: sid, "ds": last + off * h, "y": float(v), "step": h})
    return pd.DataFrame(rows)


def model_forecast(
    estimator: Any, cols: list[str], history: pd.DataFrame, freq: str, steps: int
) -> pd.DataFrame:
    out = recursive_forecast(lambda X: np.asarray(estimator.predict(X)), history, freq, steps, cols)
    out["step"] = out.groupby(SERIES, sort=False).cumcount() + 1
    out["y"] = out["y"].clip(lower=0) if (history["y"] >= 0).all() else out["y"]
    return out


@dataclass
class ForecastModel:
    """A fitted forecaster plus the history it forecasts from."""

    algorithm: str
    freq: str
    horizon: int
    history: pd.DataFrame  # series, ds, y: everything up to the end of the data
    estimator: Any = None  # None for the baselines
    columns: list[str] | None = None

    def forecast(self, steps: int | None = None) -> pd.DataFrame:
        """``steps`` periods after the end of the history, per series (default: horizon)."""
        steps = steps or self.horizon
        if self.algorithm in ("naive", "seasonal_naive"):
            return baseline_forecast(
                self.history, self.freq, steps, self.algorithm == "seasonal_naive"
            )
        return model_forecast(self.estimator, self.columns, self.history, self.freq, steps)
