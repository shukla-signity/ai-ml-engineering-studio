"""When a model should be retrained: new rows, new time coverage, drift. Pure functions."""

from datetime import datetime

import polars as pl

from studio.ml.retrain import decide, spec_time_column, time_extent
from studio.ml.taskspec import RecipeRef, TaskSpec

D = datetime


def test_enough_new_rows_triggers_a_retrain():
    d = decide(old_rows=1000, new_rows=1250, new_rows_pct=20)
    assert d["retrain"] is True and d["added_rows"] == 250 and d["added_pct"] == 25.0
    assert d["summary"].startswith("250 new row(s)")


def test_a_small_addition_does_not():
    d = decide(old_rows=1000, new_rows=1100, new_rows_pct=20)
    assert d["retrain"] is False and "below every threshold" in d["summary"]


def test_the_threshold_itself_counts_and_shrinking_data_never_does():
    assert decide(old_rows=100, new_rows=120, new_rows_pct=20)["retrain"] is True
    assert decide(old_rows=100, new_rows=50)["added_rows"] == 0
    assert decide(old_rows=100, new_rows=50)["retrain"] is False
    assert decide(old_rows=0, new_rows=10)["retrain"] is False  # no baseline to compare to


def test_new_time_coverage_triggers_even_when_the_row_count_barely_moved():
    old = (D(2023, 1, 1), D(2023, 12, 31))
    new = (D(2023, 1, 1), D(2024, 4, 1))  # 92 days = 25% of the old span further
    d = decide(old_rows=1000, new_rows=1010, old_extent=old, new_extent=new, new_time_pct=20)
    assert d["retrain"] is True
    assert next(c for c in d["checks"] if c["id"] == "new_time")["triggered"] is True


def test_no_time_column_means_that_check_cannot_fire_and_says_so():
    d = decide(old_rows=1000, new_rows=1010)
    t = next(c for c in d["checks"] if c["id"] == "new_time")
    assert t["triggered"] is False and "no time column" in t["message"]


def test_drift_is_not_monitored_yet_and_a_drift_flag_triggers():
    d = decide(old_rows=1000, new_rows=1000)
    drift = next(c for c in d["checks"] if c["id"] == "drift")
    assert drift["triggered"] is False and "not monitored" in drift["message"]
    assert decide(old_rows=1000, new_rows=1000, drift=True)["retrain"] is True
    assert decide(old_rows=1000, new_rows=1000, drift=False)["retrain"] is False


def test_time_extent_reads_text_dates_and_ignores_other_columns():
    df = pl.DataFrame({"d": ["2024-01-05", "2024-03-01", None], "n": [1, 2, 3]})
    assert time_extent(df, "d") == (D(2024, 1, 5), D(2024, 3, 1))
    assert time_extent(df, "n") is None and time_extent(df, "missing") is None
    assert time_extent(pl.DataFrame({"d": ["not a date"]}), "d") is None


def test_the_time_column_comes_from_the_spec_or_its_recipe():
    forecast = TaskSpec(task="forecast", target="y", time_column="ds", horizon=3, freq="D")
    assert spec_time_column(forecast) == "ds"
    assert spec_time_column(TaskSpec(task="regression", target="y")) is None
    recipe = TaskSpec(
        task="binary",
        label_recipe=RecipeRef(
            id="inactivity_churn",
            params={"entity_column": "cust", "time_column": "when", "window_days": 30},
        ),
    )
    assert spec_time_column(recipe) == "when"
