"""Dataset quality report: every check, its thresholds, and the LLM-safe summary.
Pure functions on Polars frames: no database needed."""

import json
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from studio.datasets import ingest_csv
from studio.quality import DEFAULT_THRESHOLDS, Thresholds, build_report, schema_summary
from studio.quality import report as report_module
from studio.quality.inference import detect_dates, is_id_like, numeric_text

T = DEFAULT_THRESHOLDS
RNG = np.random.default_rng(0)


def check(report, check_id):
    found = [c for c in report["checks"] if c["id"] == check_id]
    assert found, f"{check_id} did not run; skipped: {report['skipped']}"
    return found[0]


def status(report, check_id):
    return check(report, check_id)["status"]


def skipped_ids(report):
    return {s["id"] for s in report["skipped"]}


def codes(report, check_id):
    return {f["code"] for f in check(report, check_id)["findings"]}


def regression_frame(n=300, **extra):
    x = RNG.normal(size=n)
    data = {"x": x, "noise": RNG.normal(size=n), "y": 3 * x + RNG.normal(size=n)}
    data.update(extra)
    return pl.DataFrame(data)


def classification_frame(n=400, p=0.5):
    y = (RNG.random(n) < p).astype(int)
    return pl.DataFrame({"a": RNG.normal(size=n) + y, "b": RNG.normal(size=n), "y": y})


def assert_clean(report):
    """No check crashed, and the report is strict JSON (Postgres JSONB rejects NaN/inf)."""
    assert report["errors"] == [], report["skipped"]
    assert report["summary"]["incomplete"] is False
    json.dumps(report, allow_nan=False)


# ---- arguments & shape --------------------------------------------------------


def test_target_and_task_go_together():
    df = regression_frame()
    with pytest.raises(ValueError, match="both target and task"):
        build_report(df, target="y")
    with pytest.raises(ValueError, match="both target and task"):
        build_report(df, task="regression")


def test_rejects_bad_task_missing_target_and_empty_frame():
    df = regression_frame()
    with pytest.raises(ValueError, match="task must be"):
        build_report(df, "y", "forecasting")
    with pytest.raises(ValueError, match="not found"):
        build_report(df, "nope", "regression")
    with pytest.raises(ValueError, match="no rows"):
        build_report(df.head(0))


def test_dataset_only_report_skips_target_checks_and_says_why():
    r = build_report(regression_frame())
    assert r["scope"] == "dataset" and r["target"] is None
    for needs_target in ("target_missing", "target_values", "leakage_risk", "usable_features"):
        assert needs_target in skipped_ids(r)
    assert {s["reason"] for s in r["skipped"] if s["id"] == "leakage_risk"} == {
        "needs a target and task"
    }
    assert_clean(r)


def test_every_check_has_status_value_threshold_and_reason():
    r = build_report(regression_frame(), "y", "regression")
    assert_clean(r)
    for c in r["checks"]:
        assert c["status"] in ("pass", "warn", "fail")
        assert c["message"] and c["title"]
        assert "value" in c and "threshold" in c


def test_report_embeds_the_thresholds_it_used():
    t = Thresholds(min_rows_warn=1234)
    r = build_report(regression_frame(), "y", "regression", t)
    assert r["thresholds"]["min_rows_warn"] == 1234


def test_a_clean_dataset_is_suitable_with_no_warnings():
    r = build_report(regression_frame(), "y", "regression")
    assert r["summary"]["suitable"] is True
    assert r["summary"]["fails"] == [] and r["summary"]["warnings"] == []
    assert r["summary"]["headline"] == "Looks good."


def test_summary_lists_the_failed_checks_and_is_not_suitable():
    r = build_report(regression_frame(n=10), "y", "regression")
    assert r["summary"]["suitable"] is False
    assert "row_count" in r["summary"]["fails"]
    assert r["summary"]["headline"].startswith("Not ready")


def test_a_check_that_crashes_is_reported_not_swallowed(monkeypatch):
    def boom(ctx):
        raise RuntimeError("bug")

    monkeypatch.setattr(report_module, "check_outliers", boom)
    r = build_report(regression_frame(), "y", "regression")
    assert r["errors"] == ["outliers"]
    assert r["summary"]["incomplete"] is True
    assert "outliers" in skipped_ids(r)
    assert status(r, "row_count") == "pass"  # the rest still ran


# ---- rows & duplicates ----------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "expected"), [(19, "fail"), (20, "warn"), (199, "warn"), (200, "pass"), (5000, "pass")]
)
def test_row_count_thresholds(n, expected):
    assert status(build_report(regression_frame(n=n)), "row_count") == expected


def test_row_count_counts_only_rows_with_a_target():
    y = [None] * 190 + [1.0] * 10 + [2.0] * 10
    df = pl.DataFrame({"x": list(range(210)), "y": y})
    c = check(build_report(df, "y", "regression"), "row_count")
    assert c["value"] == 20 and c["status"] == "warn"
    only = pl.DataFrame({"x": list(range(210)), "y": [None] * 195 + list(map(float, range(15)))})
    assert status(build_report(only, "y", "regression"), "row_count") == "fail"


def test_duplicate_rows():
    base = regression_frame(n=200)
    assert status(build_report(base), "duplicate_rows") == "pass"
    few = pl.concat([base, base.head(10)])  # 10 of 210 = 4.8%
    c = check(build_report(few), "duplicate_rows")
    assert c["status"] == "warn" and 4.7 < c["value"] < 4.8
    half = pl.concat([base, base])  # 50%
    assert status(build_report(half), "duplicate_rows") == "fail"


# ---- missing, constant, identifiers --------------------------------------------


def test_missing_values_warn_but_keep_the_column_until_nearly_empty():
    n = 200
    df = regression_frame(
        n=n,
        m25=[None if i % 4 == 0 else float(i) for i in range(n)],
        m97=[float(i) if i % 33 == 0 else None for i in range(n)],
        gone=pl.Series([None] * n, dtype=pl.String),
    )
    r = build_report(df, "y", "regression")
    assert codes(r, "missing_values") == {"high_missing", "mostly_missing", "all_missing"}
    assert status(r, "missing_values") == "warn"
    assert "m25" not in r["excluded_columns"]  # imputed, not dropped
    assert r["excluded_columns"]["m97"]["reason"] == "mostly_missing"
    assert r["excluded_columns"]["gone"]["reason"] == "all_missing"


def test_constant_column_is_excluded_but_one_value_plus_missing_is_not():
    n = 100
    df = regression_frame(
        n=n,
        same=["a"] * n,
        flag=[1 if i % 3 == 0 else None for i in range(n)],  # missingness is information
    )
    r = build_report(df, "y", "regression")
    assert r["excluded_columns"]["same"]["reason"] == "constant"
    assert "flag" not in r["excluded_columns"]


@pytest.mark.parametrize(
    ("series", "name", "flagged"),
    [
        (pl.Series([f"u{i}" for i in range(100)]), "x", True),  # unique text
        (pl.Series(list(range(100))), "x", True),  # consecutive integers
        (pl.Series(list(range(0, 300, 3))), "customer_id", True),  # unique + id-ish name
        (pl.Series(list(range(0, 300, 3))), "weight", False),  # unique ints, plain name
        (pl.Series([i % 7 for i in range(100)]), "customer_id", False),  # not unique
        (pl.Series([f"u{i % 20}" for i in range(100)]), "x", False),  # repeats
        (pl.Series(RNG.normal(size=100)), "x", False),  # continuous floats are not ids
        (pl.Series([f"u{i}" for i in range(10)]), "x", False),  # too few rows to say
    ],
)
def test_identifier_detection(series, name, flagged):
    assert (is_id_like(series, name, T) is not None) is flagged


def test_identifier_columns_are_excluded_and_never_the_target():
    df = regression_frame(n=100, uid=[f"u{i}" for i in range(100)], seq=list(range(100)))
    r = build_report(df, "y", "regression")
    assert {"uid", "seq"} <= set(r["excluded_columns"])
    assert r["excluded_columns"]["uid"]["reason"] == "id_like"
    assert "y" not in r["excluded_columns"]


# ---- types & dates ----------------------------------------------------------------


def test_numbers_stored_as_text_are_found_and_read_as_numbers():
    vals = [f"${v:,.2f}" for v in RNG.uniform(1, 9000, 100)]
    s = pl.Series("p", vals)
    share, parsed = numeric_text(s, T)
    assert share == 1.0 and parsed.null_count() == 0
    assert numeric_text(pl.Series(["a", "b", "1"] * 10), T) is None
    r = build_report(regression_frame(n=100, price=vals), "y", "regression")
    assert "numeric_as_text" in codes(r, "type_issues")
    col = next(c for c in r["columns"] if c["name"] == "price")
    assert col["kind"] == "numeric" and col["stored_as_text"] and col["stats"]["max"] > 100


def test_dates_stored_as_text_are_recognised():
    days = [(date(2023, 1, 1) + timedelta(days=i)).isoformat() for i in range(60)]
    info = detect_dates(pl.Series("d", days), T)
    assert info is not None and info.layouts == {"iso_date": 1.0}
    assert info.parsed.min().date() == date(2023, 1, 1)
    assert detect_dates(pl.Series("d", ["alpha", "beta"] * 20), T) is None
    assert detect_dates(pl.Series("d", days[:5] + ["junk"] * 5), T) is None  # not mostly dates


@pytest.mark.parametrize(
    ("values", "mixed", "order"),
    [
        (["2023-01-05", "2023-02-17"] * 20, False, None),
        (["25/12/2023", "01/02/2023"] * 20, False, "day_first"),
        (["12/25/2023", "01/02/2023"] * 20, False, "month_first"),
        (["25/12/2023", "12/25/2023"] * 20, True, "conflicting"),  # both orders
        (["03/04/2023", "05/06/2023"] * 20, False, "ambiguous"),
        (["2023-01-05", "05/01/2023"] * 20, True, "ambiguous"),  # two layouts
        (["Jan 5, 2023", "5 March 2023"] * 20, True, None),
    ],
)
def test_date_layout_and_order_detection(values, mixed, order):
    info = detect_dates(pl.Series("d", values), T)
    assert info is not None
    assert (info.mixed, info.order) == (mixed, order)


def test_impossible_dates_are_counted_as_invalid_not_parsed():
    info = detect_dates(pl.Series("d", ["2023-13-45", "2023-01-05"] * 10), T)
    assert info.invalid == 10 and info.parsed.null_count() == 10


def test_type_issues_report_mixed_and_ambiguous_and_invalid_dates():
    n = 60
    mixed = ["25/12/2023", "12/25/2023"] * (n // 2)
    ambiguous = ["03/04/2023", "05/06/2023"] * (n // 2)
    bad = ["2023-13-45", "2023-01-05"] * (n // 2)
    r = build_report(pl.DataFrame({"mixed": mixed, "amb": ambiguous, "bad": bad}))
    assert codes(r, "type_issues") == {"mixed_dates", "ambiguous_dates", "invalid_dates"}


def test_date_coverage_finds_a_hole_and_the_granularity():
    days = [date(2023, 1, 1) + timedelta(days=i) for i in range(400)]
    days = [d for d in days if not 100 <= (d - date(2023, 1, 1)).days < 160]  # 60-day hole
    df = pl.DataFrame({"day": [d.isoformat() for d in days], "v": RNG.normal(size=len(days))})
    r = build_report(df)
    c = check(r, "date_coverage")
    assert c["status"] == "warn" and c["value"] == 61
    info = c["details"]["columns"]["day"]
    assert info["granularity"] == "daily" and info["gaps"] == 1
    col = next(x for x in r["columns"] if x["name"] == "day")
    assert col["date_range"]["first"].startswith("2023-01-01")


def test_date_coverage_without_gaps_passes_and_weekends_are_not_gaps():
    days = [
        d for i in range(200) if (d := date(2023, 1, 2) + timedelta(days=i)).weekday() < 5
    ]  # weekdays only
    df = pl.DataFrame({"day": [d.isoformat() for d in days], "v": np.arange(len(days)) * 1.0})
    assert status(build_report(df), "date_coverage") == "pass"


@pytest.mark.parametrize(("step", "name"), [(1, "daily"), (7, "weekly"), (30, "monthly")])
def test_granularity_names(step, name):
    days = [date(2022, 1, 1) + timedelta(days=step * i) for i in range(60)]
    df = pl.DataFrame({"d": [d.isoformat() for d in days], "v": np.arange(60) * 1.0})
    assert (
        check(build_report(df), "date_coverage")["details"]["columns"]["d"]["granularity"] == name
    )


def test_no_date_column_skips_date_checks():
    r = build_report(regression_frame(), "y", "regression")
    assert {"date_coverage", "distribution_shift"} <= skipped_ids(r)


# ---- outliers ---------------------------------------------------------------------


def test_outliers_flag_a_heavy_tail_and_ignore_a_clean_column():
    n = 400
    v = RNG.normal(size=n)
    v[:60] = RNG.uniform(50, 100, 60)  # 15% extreme
    r = build_report(pl.DataFrame({"clean": RNG.normal(size=n), "tail": v}))
    assert {f["column"] for f in check(r, "outliers")["findings"]} == {"tail"}


def test_a_mostly_constant_column_has_no_outliers_to_report():
    """With half or more of the values identical the IQR is zero and the spikes are the data
    (think "refund amount", zero for most orders), so they are not called errors."""
    v = np.zeros(300)
    v[:30] = 1000.0
    r = build_report(pl.DataFrame({"v": v, "w": RNG.normal(size=300)}))
    assert {f["column"] for f in check(r, "outliers")["findings"]} == set()


def test_outliers_skip_columns_without_spread_and_never_produce_nan():
    df = pl.DataFrame({"flat": [5.0] * 100, "also": RNG.normal(size=100)})
    r = build_report(df)
    assert {f["column"] for f in check(r, "outliers")["findings"]} == set()
    assert_clean(r)


# ---- target checks --------------------------------------------------------------------


def test_target_missing_thresholds():
    n = 200
    for missing, expected in [(0, "pass"), (9, "pass"), (12, "warn"), (120, "fail")]:
        y = [None] * missing + [float(i) for i in range(n - missing)]
        df = pl.DataFrame({"x": RNG.normal(size=n), "y": y})
        assert status(build_report(df, "y", "regression"), "target_missing") == expected


def test_target_values_regression_needs_a_number():
    df = pl.DataFrame({"x": RNG.normal(size=60), "y": ["a", "b", "c"] * 20})
    c = check(build_report(df, "y", "regression"), "target_values")
    assert c["status"] == "fail" and "Classification" in c["message"]
    text_nums = pl.DataFrame({"x": RNG.normal(size=60), "y": [f"${i}.50" for i in range(60)]})
    c = check(build_report(text_nums, "y", "regression"), "target_values")
    assert c["status"] == "fail" and "stored as text" in c["message"]


def test_target_values_needs_two_distinct_values():
    df = pl.DataFrame({"x": RNG.normal(size=60), "y": [1] * 60})
    r = build_report(df, "y", "classification")
    assert (
        status(r, "target_values") == "fail"
        and "single value" in check(r, "target_values")["message"]
    )
    assert {"task_fit", "class_balance"} <= skipped_ids(r)
    assert r["summary"]["suitable"] is False


def test_task_fit_warns_when_the_task_looks_wrong():
    n = 300
    x = RNG.normal(size=n)
    cont = pl.DataFrame({"x": x, "y": RNG.normal(size=n)})
    assert status(build_report(cont, "y", "classification"), "task_fit") == "warn"
    many = pl.DataFrame({"x": x, "y": [f"c{i % 80}" for i in range(n)]})
    assert status(build_report(many, "y", "classification"), "task_fit") == "warn"
    binary = pl.DataFrame({"x": x, "y": [i % 2 for i in range(n)]})
    assert status(build_report(binary, "y", "regression"), "task_fit") == "warn"
    assert status(build_report(binary, "y", "classification"), "task_fit") == "pass"
    assert status(build_report(cont, "y", "regression"), "task_fit") == "pass"


@pytest.mark.parametrize(("minority", "expected"), [(250, "pass"), (30, "warn"), (3, "fail")])
def test_class_balance_thresholds(minority, expected):
    n = 1000
    y = ["rare"] * minority + ["common"] * (n - minority)
    df = pl.DataFrame({"x": RNG.normal(size=n), "y": y})
    c = check(build_report(df, "y", "classification"), "class_balance")
    assert c["status"] == expected
    assert c["details"]["classes"][0]["value"] == "common"


def test_class_balance_is_for_classification_only():
    assert "class_balance" in skipped_ids(build_report(regression_frame(), "y", "regression"))


# ---- leakage ------------------------------------------------------------------------------


def test_a_copy_of_the_target_is_excluded_for_regression():
    df = regression_frame(n=400)
    df = df.with_columns((pl.col("y") * 100).round().alias("y_cents"))
    r = build_report(df, "y", "regression")
    assert r["excluded_columns"]["y_cents"]["reason"] == "leakage"
    assert "leakage_excluded" in codes(r, "leakage_risk")
    assert status(r, "leakage_risk") == "warn"  # handled automatically: not a blocker
    assert r["summary"]["suitable"] is True
    col = next(c for c in r["columns"] if c["name"] == "y_cents")
    assert col["predictive_strength"] >= 0.98 and col["role"] == "excluded"


def test_a_target_derived_category_is_excluded_for_classification():
    n = 600
    y = RNG.choice(["churned", "stayed"], n)
    df = pl.DataFrame(
        {
            "tenure": RNG.normal(size=n),
            "outcome_code": np.where(y == "churned", "C", "S"),  # leaks, via a category
            "outcome_amount": np.where(y == "churned", 1.0, 0.0) + RNG.normal(0, 0.01, n),
            "y": y,
        }
    )
    r = build_report(df, "y", "classification")
    assert {"outcome_code", "outcome_amount"} <= set(r["excluded_columns"])
    assert "tenure" not in r["excluded_columns"]


def test_a_strong_but_honest_feature_is_not_flagged():
    n = 600
    x = RNG.normal(size=n)
    df = pl.DataFrame({"x": x, "y": 2 * x + RNG.normal(0, 1.5, n)})  # R^2 around 0.6
    r = build_report(df, "y", "regression")
    assert status(r, "leakage_risk") == "pass"
    assert 0.3 < check(r, "leakage_risk")["value"] < 0.9
    assert r["excluded_columns"] == {}


def test_noise_does_not_look_like_leakage_even_with_many_columns():
    n = 120
    df = pl.DataFrame(
        {f"n{i}": np.random.default_rng(i).normal(size=n) for i in range(80)}
        | {"y": np.random.default_rng(999).integers(0, 2, n)}
    )
    r = build_report(df, "y", "classification")
    assert status(r, "leakage_risk") == "pass", check(r, "leakage_risk")["findings"]


def test_missingness_itself_can_leak():
    n = 400
    y = RNG.integers(0, 2, n)
    refund_date = [float(i) if label else None for i, label in enumerate(y)]
    df = pl.DataFrame({"x": RNG.normal(size=n), "refund_date": refund_date, "y": y})
    r = build_report(df, "y", "classification")
    assert r["excluded_columns"]["refund_date"]["reason"] == "leakage"


def test_a_suspicious_name_plus_real_signal_is_flagged_but_kept():
    n = 600
    y = RNG.integers(0, 2, n)
    df = pl.DataFrame(
        {
            "cancel_reason_score": y
            + RNG.normal(0, 0.5, n),  # strong but not extreme signal, telling name
            "age": RNG.normal(size=n),
            "y": y,
        }
    )
    r = build_report(df, "y", "classification")
    assert "leakage_name_hint" in codes(r, "leakage_risk")
    assert "cancel_reason_score" not in r["excluded_columns"]


def test_leakage_is_skipped_when_there_are_too_few_rows():
    r = build_report(regression_frame(n=40), "y", "regression")
    assert "leakage_risk" in skipped_ids(r)
    assert "fewer than 50" in next(s["reason"] for s in r["skipped"] if s["id"] == "leakage_risk")


def test_leakage_uses_a_stratified_sample_on_large_data():
    n = 5000
    y = np.array([1] * 60 + [0] * (n - 60))
    df = pl.DataFrame({"x": RNG.normal(size=n), "z": RNG.normal(size=n), "y": y})
    r = build_report(df, "y", "classification", Thresholds(leakage_rows=500))
    assert r["sampling"]["sampled"] is True and r["sampling"]["of"] == n
    assert r["sampling"]["rows"] < 700
    assert_clean(r)
    # the rare class must survive sampling, or balance could not be judged on it
    sample, _ = report_module._stratified_sample(df, "y", "classification", 500, 42)
    assert sample.filter(pl.col("y") == 1).height >= 50


def test_small_data_is_not_sampled():
    r = build_report(regression_frame(), "y", "regression")
    assert r["sampling"]["sampled"] is False


def test_usable_features_fails_when_nothing_is_left():
    df = pl.DataFrame({"id": list(range(100)), "same": [1] * 100, "y": RNG.normal(size=100)})
    r = build_report(df, "y", "regression")
    assert status(r, "usable_features") == "fail"
    assert r["summary"]["suitable"] is False


# ---- representativeness -----------------------------------------------------------------------


def test_thin_segments_are_flagged():
    n = 500
    seg = ["big"] * 440 + [f"tiny{i}" for i in range(60)]  # 12% of rows in 60 one-row groups
    df = pl.DataFrame({"seg": seg, "x": RNG.normal(size=n), "y": RNG.normal(size=n)})
    r = build_report(df, "y", "regression")
    # 61 distinct values is above the cardinality cap, so use a narrower column too
    assert "segment_coverage" in skipped_ids(r) or status(r, "segment_coverage") == "pass"
    seg2 = ["big"] * 450 + ["a"] * 20 + ["b"] * 15 + ["c"] * 15
    df2 = pl.DataFrame({"seg": seg2, "x": RNG.normal(size=n), "y": RNG.normal(size=n)})
    c = check(build_report(df2, "y", "regression"), "segment_coverage")
    assert c["status"] == "warn" and c["findings"][0]["value"] == 10.0


def test_recent_period_shift_is_detected_and_stable_data_is_not_flagged():
    n = 600
    days = [(date(2022, 1, 1) + timedelta(days=i)).isoformat() for i in range(n)]
    stable = pl.DataFrame({"day": days, "x": RNG.normal(size=n), "y": RNG.normal(size=n)})
    c = check(build_report(stable, "y", "regression"), "distribution_shift")
    assert c["status"] == "pass" and c["value"] < 0.25

    x = np.concatenate([RNG.normal(0, 1, 480), RNG.normal(4, 1, 120)])
    shifted = pl.DataFrame({"day": days, "x": x, "y": RNG.normal(size=n)})
    r = build_report(shifted, "y", "regression")
    c = check(r, "distribution_shift")
    assert c["status"] == "warn" and [f["column"] for f in c["findings"]] == ["x"]
    assert c["findings"][0]["value"] > 1


def test_shift_follows_the_dates_not_the_row_order():
    n = 600
    days = [(date(2022, 1, 1) + timedelta(days=i)).isoformat() for i in range(n)]
    x = np.concatenate([RNG.normal(0, 1, 480), RNG.normal(4, 1, 120)])
    order = RNG.permutation(n)  # same data, shuffled rows
    shuffled = pl.DataFrame(
        {"day": [days[i] for i in order], "x": x[order], "y": RNG.normal(size=n)}
    )
    assert status(build_report(shuffled, "y", "regression"), "distribution_shift") == "warn"


def test_categorical_shift_and_a_rising_share_of_missing_values():
    n = 600
    days = [(date(2022, 1, 1) + timedelta(days=i)).isoformat() for i in range(n)]
    cat = ["a"] * 480 + ["b"] * 120
    missing = [1.0] * 480 + [None] * 120
    df = pl.DataFrame({"day": days, "cat": cat, "m": missing, "y": RNG.normal(size=n)})
    got = {
        f["column"]
        for f in check(build_report(df, "y", "regression"), "distribution_shift")["findings"]
    }
    assert got == {"cat", "m"}


# ---- robustness ---------------------------------------------------------------------------------


def test_columns_named_like_polars_internals_do_not_break_counting():
    n = 60
    df = pl.DataFrame(
        {
            "count": ["a", "b"] * (n // 2),
            "len": RNG.normal(size=n),
            "v": ["u", "w", "w"] * (n // 3),
            "n": RNG.normal(size=n),
        }
    )
    assert_clean(build_report(df, "count", "classification"))
    assert_clean(build_report(df, "n", "regression"))


@pytest.mark.parametrize(
    "frame",
    [
        pl.DataFrame({"y": [1.0, 2.0, 3.0] * 20}),
        pl.DataFrame({"f": [True, False, None] * 20, "y": [1, 0, 1] * 20}),
        pl.DataFrame({"x": [2**62] * 30 + [1] * 30, "y": [1.0, 2.0] * 30}),
        pl.DataFrame({"naïve 名前": ["é", "ü"] * 30, "y": [1, 2] * 30}),
        pl.DataFrame({"x": [5.0] * 60, "y": RNG.normal(size=60)}),
    ],
    ids=["one-column", "bool-with-null", "huge-ints", "unicode", "constant-feature"],
)
def test_odd_frames_never_crash_or_emit_nan(frame):
    task = "regression" if frame["y"].dtype.is_float() else "classification"
    assert_clean(build_report(frame, "y", task))
    assert_clean(build_report(frame))


def test_ingested_csv_with_awkward_values_produces_a_json_safe_report():
    rows = ["a,b,c,y"] + [
        f"{i},{'x' if i % 2 else ''},{'inf' if i % 9 == 0 else i / 7},{i % 2}" for i in range(80)
    ]
    ing = ingest_csv("\n".join(rows).encode())
    assert_clean(build_report(ing.frame, "y", "classification"))


def test_report_is_reproducible():
    df = classification_frame()
    a, b = build_report(df, "y", "classification"), build_report(df, "y", "classification")
    a.pop("generated_at"), b.pop("generated_at")
    assert a == b


def test_column_details_carry_kind_stats_flags_and_role():
    df = regression_frame(n=200, city=["a", "b"] * 100, uid=[f"u{i}" for i in range(200)])
    r = build_report(df, "y", "regression")
    cols = {c["name"]: c for c in r["columns"]}
    assert cols["y"]["role"] == "target" and cols["x"]["role"] == "feature"
    assert cols["x"]["kind"] == "numeric" and "median" in cols["x"]["stats"]
    assert cols["city"]["kind"] == "categorical"
    assert cols["city"]["top_values"][0] == {"value": "a", "count": 100, "share": 0.5}
    assert cols["uid"]["role"] == "excluded" and cols["uid"]["flags"] == ["id_like"]


# ---- schema_summary: what an LLM may see ---------------------------------------------------------


def make_ingested():
    n = 120
    rows = ["customer,city,age,signup,spend"]
    for i in range(n):
        rows.append(
            f"c{i},{'Paris' if i % 2 else 'Rome'},{20 + i % 40},2023-01-{1 + i % 28:02d},{i * 1.5}"
        )
    return ingest_csv("\n".join(rows).encode())


def test_schema_summary_has_names_and_statistics_but_no_values_by_default():
    ing = make_ingested()
    rep = build_report(ing.frame, "spend", "regression")
    s = schema_summary(ing.profile, rep)
    text = json.dumps(s)
    assert s["rows"] == 120
    by = {c["name"]: c for c in s["columns"]}
    assert set(by) == {"customer", "city", "age", "signup", "spend"}
    assert by["age"]["kind"] == "numeric" and by["age"]["min"] == 20 and by["age"]["max"] == 59
    assert by["signup"]["kind"] == "datetime" and by["signup"]["date_first"].startswith(
        "2023-01-01"
    )
    assert by["customer"]["excluded_reason"] == "id_like"
    assert by["city"]["n_unique"] == 2
    # no row data: neither category values nor identifiers appear anywhere
    assert "Paris" not in text and "Rome" not in text and "c17" not in text
    assert "top_values" not in text
    assert s["quality"]["scope"] == "dataset+target"
    assert "message" not in text  # check messages can quote values


def test_schema_summary_top_values_are_strictly_opt_in():
    ing = make_ingested()
    rep = build_report(ing.frame, "spend", "regression")
    s = schema_summary(ing.profile, rep, include_top_values=True)
    city = next(c for c in s["columns"] if c["name"] == "city")
    assert {v["value"] for v in city["top_values"]} == {"Paris", "Rome"}


def test_schema_summary_works_from_the_profile_alone():
    ing = make_ingested()
    s = schema_summary(ing.profile)
    assert "quality" not in s
    assert {c["name"]: c["kind"] for c in s["columns"]}["age"] == "numeric"
    json.dumps(s, allow_nan=False)
