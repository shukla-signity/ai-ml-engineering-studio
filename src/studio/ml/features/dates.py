"""Turn a text or datetime column into timestamps, the same way at fit and predict time."""

import pandas as pd
import polars as pl

from studio.quality.config import Thresholds
from studio.quality.inference import detect_dates


def date_order(s: pd.Series) -> str | None:
    """None if the column isn't dates; else 'day_first' | 'month_first' | 'iso' (decided
    once at fit time, so a small prediction batch can't flip the reading)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return "iso"
    if s.dtype != object and not pd.api.types.is_string_dtype(s):
        return None
    info = detect_dates(pl.from_pandas(s.astype("string").reset_index(drop=True)), Thresholds())
    if info is None:
        return None
    return (
        "month_first"
        if info.order == "month_first"
        else ("day_first" if info.order in ("day_first", "conflicting") else "iso")
    )


def parse_dates(s: pd.Series, order: str | None = None) -> pd.Series:
    """Timestamps (NaT where unparseable). ``order`` from ``date_order``; None = detect."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    order = order or date_order(s) or "iso"
    return pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=order == "day_first")
