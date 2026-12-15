import numpy as np
import pandas as pd
import pytest

from studio.ml.automl import metrics as M
from studio.ml.automl import run_experiment, splits
from studio.ml.automl import tabular as tab
from studio.ml.automl.candidates import CANDIDATES, select_candidates
from studio.ml.automl.forecasting import run_forecast
from studio.ml.features.forecast import resample_series
from studio.ml.taskspec import RecipeRef, TaskSpec
from studio.ml.train import TrainingError


def make_xy(n=500, seed=0, noise=20.0):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, n)
    city = rng.choice(["a", "b", "c", "d"], n)
    spend = age * 10 + (city == "a") * 200 + rng.normal(0, noise, n)
    X = pd.DataFrame({"age": age, "city": city, "noise": rng.normal(size=n)})
    return X, pd.Series(spend)


# ---- candidate selection rules --------------------------------------------------------


def ids(task, rows, feats=10):
    run, skipped = select_candidates(task, rows, feats)
    return [c.id for c in run], {s["id"]: s["reason"] for s in skipped}


def test_baseline_and_linear_always_run_and_lightgbm_runs_at_any_size():
    for rows in (50, 5_000, 5_000_000):
        run, _ = ids("binary", rows, feats=5)
        assert {"baseline", "linear", "lightgbm"} <= set(run)


def test_trees_are_skipped_when_the_data_is_too_big_for_them():
    run, why = ids("regression", 60_000)
    assert "decision_tree" not in run and "60,000 rows" in why["decision_tree"]
    assert "random_forest" in run
    run, why = ids("regression", 300_000)
    assert "random_forest" not in run and "random_forest" in why


def test_expensive_models_are_skipped_over_the_compute_budget():
    run, skipped = select_candidates("regression", 40_000, 20_000, cost_budget=1e8)
    assert {c.id for c in run} == {"baseline", "linear"}
    assert all("cost" in s["reason"] for s in skipped)


def test_registry_complexity_order_is_strict():
    order = [c.complexity for c in CANDIDATES]
    assert order == sorted(set(order))


# ---- splits ---------------------------------------------------------------------------


def test_duplicates_are_removed_before_splitting():
    X, y = make_xy(100)
    X2, y2, _, removed = splits.dedupe(pd.concat([X, X.head(10)]), pd.concat([y, y.head(10)]))
    assert removed == 10 and len(X2) == 100


def test_grouped_holdout_never_splits_an_entity():
    X, y = make_xy(300)
    groups = pd.Series(np.repeat(np.arange(60), 5))
    for clf in (False, True):
        target = (y > y.median()).astype(int) if clf else y
        tr, te = splits.holdout(X, target, groups, clf)
        assert not set(groups[tr]) & set(groups[te])
        assert len(te) > 0


def test_stratified_holdout_keeps_class_balance():
    y = pd.Series([0] * 180 + [1] * 20)
    X = pd.DataFrame({"a": range(200)})
    _, te = splits.holdout(X, y, None, True)
    assert abs(y.iloc[te].mean() - 0.1) < 0.03


def test_chronological_split_is_in_time_order_and_needs_history():
    p = pd.date_range("2024-01-01", periods=30, freq="D")
    s = splits.chronological(p, 5)
    assert s["train"].max() < s["validation"].min() <= s["validation"].max() < s["test"].min()
    assert [len(s[k]) for k in ("train", "validation", "test")] == [20, 5, 5]
    with pytest.raises(ValueError, match="at least 15"):
        splits.chronological(p[:14], 5)


# ---- metrics --------------------------------------------------------------------------


def test_primary_metric_follows_the_task_and_imbalance():
    assert M.primary_metric("binary", pd.Series([0] * 50 + [1] * 50)) == "roc_auc"
    assert M.primary_metric("binary", pd.Series([0] * 95 + [1] * 5)) == "pr_auc"
    assert M.primary_metric("multiclass") == "f1_macro"
    assert M.primary_metric("regression") == "mae"
    assert M.primary_metric("forecast") == "wape"


def test_mape_is_withheld_when_actuals_are_near_zero():
    assert M.regression_metrics([0, 1, 2], [0.1, 1, 2])["mape"] is None
    assert M.regression_metrics([10, 20, 30], [11, 19, 33])["mape"] == pytest.approx(
        0.0833, abs=0.001
    )


def test_classification_metrics_are_complete_for_binary():
    y = pd.Series(["no"] * 60 + ["yes"] * 40)
    p = np.where(y == "yes", 0.8, 0.2)
    m = M.classification_metrics(y, np.c_[1 - p, p], np.array(["no", "yes"]))
    assert m["accuracy"] == 1 and m["roc_auc"] == 1 and m["pr_auc"] == 1
    assert m["confusion_matrix"]["matrix"] == [[60, 0], [0, 40]]
    assert set(m["per_class"]) == {"no", "yes"} and m["calibration"] and "brier" in m


# ---- tabular experiments --------------------------------------------------------------


def test_regression_experiment_records_everything_and_passes_the_gate():
    X, y = make_xy()
    o = tab.run_tabular(X, y, "regression")
    assert o.primary_metric == "mae" and o.gate["passed"]
    assert o.test_metrics["r2"] > 0.9 and o.winner != "baseline"
    done = {c.id: c for c in o.candidates if c.status == "done"}
    assert {"baseline", "linear", "lightgbm"} <= set(done)
    assert all(c.fit_seconds >= 0 and c.peak_rss_mb > 0 for c in done.values())
    assert sum(c.selected for c in o.candidates) == 1
    assert o.split["n_train"] + o.split["n_test"] == 500
    assert o.model.predict(X.head(3)).shape == (3,)  # raw columns in, predictions out
    assert o.selection["reasons"]


def test_the_baseline_never_wins_and_noise_fails_the_gate():
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"a": rng.normal(size=300), "b": rng.choice(list("xyz"), 300)})
    y = pd.Series(rng.normal(size=300))
    o = tab.run_tabular(X, y, "regression")
    assert o.winner != "baseline"
    assert not o.gate["passed"]
    failed = [c for c in o.gate["checks"] if c["status"] == "fail"]
    assert failed and "baseline" in failed[0]["reason"] or "constant" in failed[0]["reason"]


def test_imbalanced_binary_uses_pr_auc_and_reports_probability_metrics():
    X, spend = make_xy(600, seed=2)
    y = pd.Series(np.where(spend > np.quantile(spend, 0.93), "churn", "stay"))
    o = tab.run_tabular(X, y, "binary")
    assert o.primary_metric == "pr_auc" and o.classes == ["churn", "stay"]
    for k in ("roc_auc", "pr_auc", "brier", "calibration", "confusion_matrix"):
        assert k in o.test_metrics
    assert o.model.predict_proba(X.head(2)).shape == (2, 2)


def test_multiclass_experiment():
    X, spend = make_xy(500, seed=4)
    y = pd.Series(pd.qcut(spend, 3, labels=["low", "mid", "high"]).astype(str))
    o = tab.run_tabular(X, y, "multiclass")
    assert o.primary_metric == "f1_macro" and len(o.classes) == 3
    assert o.test_metrics["f1_macro"] > 0.7


def test_the_experiment_is_reproducible():
    X, y = make_xy(300)
    a, b = tab.run_tabular(X, y, "regression"), tab.run_tabular(X, y, "regression")
    assert a.winner == b.winner
    assert [c.cv_score for c in a.candidates] == [c.cv_score for c in b.candidates]
    assert a.test_metrics["mae"] == b.test_metrics["mae"]


def test_one_failing_candidate_does_not_sink_the_experiment(monkeypatch):
    X, y = make_xy(200)

    def boom(task):
        raise RuntimeError("kaboom")

    bad = next(c for c in CANDIDATES if c.id == "random_forest")
    monkeypatch.setattr("studio.ml.automl.candidates.BY_ID", {})  # not used by tabular
    monkeypatch.setattr(tab, "select_candidates", lambda *a, **k: (
        [type(bad)(**{**bad.__dict__, "make": boom}) if c.id == "random_forest" else c
         for c in select_candidates("regression", 200, 3)[0]], []))  # fmt: skip
    o = tab.run_tabular(X, y, "regression")
    failed = [c for c in o.candidates if c.status == "failed"]
    assert [c.id for c in failed] == ["random_forest"] and "kaboom" in failed[0].note
    assert o.winner != "random_forest"


def test_tiny_or_degenerate_data_is_refused_clearly():
    X, y = make_xy(10)
    with pytest.raises(TrainingError, match="at least"):
        tab.run_tabular(X, y, "regression")
    X, y = make_xy(100)
    with pytest.raises(TrainingError, match="2 distinct"):
        tab.run_tabular(X, pd.Series(["a"] * 100), "binary")
    with pytest.raises(TrainingError, match="numeric"):
        tab.run_tabular(X, pd.Series(["a", "b"] * 50), "regression")


def test_weak_segments_are_flagged_from_out_of_fold_predictions():
    rng = np.random.default_rng(5)
    n = 900
    seg = rng.choice(["good", "bad"], n, p=[0.7, 0.3])
    x = rng.normal(size=n)
    y = np.where(seg == "good", x > 0, rng.random(n) > 0.5).astype(int)  # "bad" is pure noise
    o = tab.run_tabular(pd.DataFrame({"x": x, "seg": seg}), pd.Series(y), "binary")
    weak = {(s["column"], s["value"]) for s in o.segments if s["weak"]}
    assert ("seg", "bad") in weak
    assert any(c["id"] == "segments" and c["status"] == "warn" for c in o.gate["checks"])


def test_excluded_columns_are_not_used_as_features():
    X, y = make_xy(300)
    X["leaky"] = y + 1
    o = tab.run_tabular(X, y, "regression", excluded={"leaky": {"reason": "leakage"}})
    assert "leaky" not in o.input_columns
    assert o.feature_config["excluded"]["leaky"] == "leakage"


# ---- forecasting ----------------------------------------------------------------------


def series_frame(n=300, seed=1, trend=0.2, weekly=20.0, noise=3.0):
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2024-01-01", periods=n, freq="D")
    y = 100 + weekly * np.sin(2 * np.pi * ds.day_of_week / 7) + trend * np.arange(n)
    df = pd.DataFrame({"d": ds, "v": y + rng.normal(0, noise, n)})
    return resample_series(df, "d", "v", "D")


def test_forecast_split_is_chronological_and_error_is_reported_per_step():
    o = run_forecast(series_frame(), "D", 14)
    assert o.split["periods"] == {"train": 272, "validation": 14, "test": 14}
    assert set(o.test_metrics["error_by_step"]) == set(range(1, 15))
    assert {"naive", "seasonal_naive", "ridge_lags", "lightgbm_lags"} <= {
        c.id for c in o.candidates if c.status == "done"
    }
    fc = o.model.forecast(5)
    assert len(fc) == 5 and fc["ds"].min() > o.model.history["ds"].max()


def test_a_forecast_that_cannot_beat_seasonal_naive_fails_the_gate():
    o = run_forecast(series_frame(noise=0.0, trend=0.0), "D", 14)  # perfectly repeating week
    assert not o.gate["passed"]
    assert o.gate["checks"][0]["id"] == "beats_baseline"


def test_forecast_needs_enough_history():
    with pytest.raises(TrainingError, match="at least"):
        run_forecast(series_frame(n=30), "D", 14)


def test_seasonal_naive_is_skipped_without_two_full_seasons():
    o = run_forecast(series_frame(n=40), "D", 10)
    sk = next(c for c in o.candidates if c.id == "seasonal_naive")
    assert sk.status == "done"  # 20 train periods >= 2 x 7
    o = run_forecast(resample_series(
        pd.DataFrame({"d": pd.date_range("2024-01-31", periods=14, freq="MS"),
                      "v": np.arange(14.0)}), "d", "v", "M"), "M", 4)  # fmt: skip
    assert next(c for c in o.candidates if c.id == "seasonal_naive").status == "skipped"


# ---- specs end to end -----------------------------------------------------------------


def transactions(seed=0, customers=120):
    """Customers who stop buying early (churners) and ones who buy through to the end."""
    rng = np.random.default_rng(seed)
    start, rows = pd.Timestamp("2024-01-01"), []
    for c in range(customers):
        stops = rng.random() < 0.4
        days = np.sort(rng.integers(0, 150 if stops else 400, rng.integers(2, 12)))
        if not stops:
            days = np.append(days, 399)
        for d in days:
            rows.append(
                {
                    "customer": f"c{c}",
                    "date": start + pd.Timedelta(days=int(d)),
                    "amount": float(rng.integers(5, 100)),
                    "product": str(rng.choice(["x", "y"])),
                }
            )
    return pd.DataFrame(rows)


def test_churn_recipe_trains_on_features_from_before_the_cutoff():
    spec = TaskSpec(task="binary", label_recipe=RecipeRef(
        id="inactivity_churn", params={"entity_column": "customer", "time_column": "date",
                                       "window_days": 60}), amount_column="amount")  # fmt: skip
    o = run_experiment(transactions(), spec)
    assert o.task == "binary" and o.winner != "baseline"
    assert {"recency_days", "frequency"} <= set(o.input_columns)
    assert o.split["n_rows"] > 50


def test_entity_column_groups_the_split():
    X, y = make_xy(400)
    df = X.assign(spend=y, cust=np.repeat(np.arange(100), 4))
    o = run_experiment(df, TaskSpec(task="regression", target="spend", entity_column="cust"))
    assert o.split["grouped"] and "cust" not in o.input_columns


def test_grouped_data_trains_every_candidate_including_the_baseline():
    X, y = make_xy(400)
    df = X.assign(spend=y, cust=np.repeat(np.arange(100), 4))
    o = run_experiment(df, TaskSpec(task="regression", target="spend", entity_column="cust"))
    failed = [(r.id, r.note) for r in o.candidates if r.status == "failed"]
    assert not failed


def test_forecast_spec_resamples_then_forecasts():
    f = series_frame()
    df = pd.DataFrame({"date": f["ds"], "sales": f["y"]})
    o = run_experiment(df, TaskSpec(task="forecast", target="sales", time_column="date",
                                    horizon=7, freq="D"))  # fmt: skip
    assert o.task == "forecast" and o.split["horizon"] == 7


def test_one_standard_error_rule_uses_the_real_number_of_folds():
    a = tab.CandidateResult("linear", "Linear", "done", "")
    b = tab.CandidateResult("random_forest", "Random forest", "done", "")
    a.adjusted, a.cv_score, a.cv_std = 0.80, 0.80, 0.2
    b.adjusted, b.cv_score, b.cv_std = 0.90, 0.90, 0.2  # 0.10 ahead
    # five folds: se = 0.089, the lead is bigger, so the better model wins;
    # two folds: se = 0.141, the lead is within noise, so the simpler model is chosen
    assert tab._choose([a, b], "roc_auc", 5)[0].id == "random_forest"
    assert tab._choose([a, b], "roc_auc", 2)[0].id == "linear"
