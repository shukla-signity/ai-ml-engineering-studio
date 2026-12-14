"""Should a model be retrained on a newer version of its data?

Three independent triggers, any one is enough:

* **new rows**: the dataset has grown by at least ``new_rows_pct`` percent;
* **new time coverage**: its time column now reaches at least ``new_time_pct`` percent of the old
  time span past the old end (so a model trained on 2023 hears about 2024);
* **drift**: the monitor says live inputs no longer look like the training data. Monitoring
  arrives in Phase 5E, so until then this trigger is reported as "not monitored" and never fires.

This only *recommends*. Retraining is always a full retrain (no incremental training), and the
new model still has to beat the production one before it can be promoted.
"""

from typing import Any

import polars as pl

from studio.ml.recipes import RECIPES
from studio.ml.taskspec import TaskSpec


def spec_time_column(spec: TaskSpec) -> str | None:
    """The column that says when each row happened, if the task has one."""
    if spec.time_column:
        return spec.time_column
    if spec.label_recipe is not None and spec.label_recipe.id in RECIPES:
        try:
            return getattr(RECIPES[spec.label_recipe.id].parse(spec.label_recipe.params),
                           "time_column", None)  # fmt: skip
        except ValueError:
            return None
    return None


def time_extent(df: pl.DataFrame, column: str) -> tuple[Any, Any] | None:
    """(earliest, latest) of a column holding dates as text or timestamps; None if it has none."""
    if column not in df.columns:
        return None
    s = df[column]
    if s.dtype == pl.String:
        try:
            s = s.str.to_datetime(strict=False, time_unit="us")
        except pl.exceptions.PolarsError:  # nothing in it looks like a date
            return None
    elif s.dtype == pl.Date:
        s = s.cast(pl.Datetime("us"))
    elif not s.dtype.is_temporal():
        return None
    s = s.drop_nulls()
    return (s.min(), s.max()) if len(s) else None


def decide(
    *,
    old_rows: int,
    new_rows: int,
    old_extent: tuple[Any, Any] | None = None,
    new_extent: tuple[Any, Any] | None = None,
    drift: bool | None = None,
    new_rows_pct: float = 20.0,
    new_time_pct: float = 20.0,
) -> dict[str, Any]:
    added = max(0, new_rows - old_rows)
    added_pct = round(100 * added / old_rows, 2) if old_rows else 0.0
    reasons: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    rows_hit = added_pct >= new_rows_pct and added > 0
    checks.append({
        "id": "new_rows", "triggered": rows_hit, "value": added_pct, "threshold": new_rows_pct,
        "message": f"{added} new row(s), {added_pct:g}% more than before "
        f"(retrain at {new_rows_pct:g}%).",
    })  # fmt: skip

    time_pct = None
    if old_extent and new_extent:
        span = (old_extent[1] - old_extent[0]).total_seconds()
        extra = (new_extent[1] - old_extent[1]).total_seconds()
        if span > 0:
            time_pct = round(100 * max(0.0, extra) / span, 2)
    time_hit = time_pct is not None and time_pct >= new_time_pct and time_pct > 0
    checks.append({
        "id": "new_time", "triggered": bool(time_hit), "value": time_pct,
        "threshold": new_time_pct,
        "message": "the data has no time column to measure new coverage with"
        if time_pct is None
        else f"the data now reaches {time_pct:g}% of the old time span further "
        f"(retrain at {new_time_pct:g}%).",
    })  # fmt: skip

    checks.append({
        "id": "drift", "triggered": bool(drift), "value": drift, "threshold": None,
        "message": "drift is not monitored yet" if drift is None
        else "drift was detected in live inputs" if drift else "no drift detected",
    })  # fmt: skip

    reasons = [c for c in checks if c["triggered"]]
    return {
        "retrain": bool(reasons),
        "old_rows": old_rows,
        "new_rows": new_rows,
        "added_rows": added,
        "added_pct": added_pct,
        "checks": checks,
        "summary": reasons[0]["message"] if reasons else "the new data is below every threshold",
    }
