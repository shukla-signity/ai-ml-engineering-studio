"""Calibration, conformal intervals, the drift reference, explanations and the model card.

The first half tests the maths on synthetic numbers with a known answer; the second half trains
real models (a few seconds each) and checks the saved summaries against the held-out test rows.
"""

import numpy as np
import pandas as pd
import pytest

from studio.ml import uncertainty as U
from studio.ml.automl.forecasting import run_forecast
from studio.ml.automl.tabular import run_tabular
from studio.ml.explain import explain, method_for
from studio.ml.reference import column_psi, input_warnings, psi

RNG = np.random.default_rng(7)


# ---- conformal intervals ------------------------------------------------------------


def test_conformal_quantile_is_the_finite_sample_rank():
    errs = np.arange(1, 101, dtype=float)  # 1..100
    assert U.conformal_quantile(errs, 0.9) == 91.0  # ceil(101 * 0.9) = 91st smallest
    assert U.conformal_quantile(errs[:5], 0.9) == 5.0  # too few: the largest error
    with pytest.raises(ValueError):
        U.conformal_quantile(np.array([]))


def test_interval_covers_about_the_target_share_of_new_rows():
    n = 4000
    y = RNG.normal(0, 3, n)
    pred = y + RNG.normal(0, 2, n)  # the model's errors are N(0, 2)
    fit = U.fit_interval(y[:2000], pred[:2000], y[2000:], pred[2000:])
    assert fit["status"] == "applied" and fit["coverage"] == 0.9
    assert 0.87 <= fit["test_coverage"] <= 0.93
    assert fit["q"] == pytest.approx(2 * 1.645, rel=0.1)


def test_interval_needs_enough_rows_and_never_goes_below_zero_for_counts():
    assert U.fit_interval(np.arange(10.0), np.arange(10.0))["status"] == "unavailable"
    y = np.abs(RNG.normal(10, 2, 300))
    fit = U.fit_interval(y, y + RNG.normal(0, 8, 300))
    assert fit["non_negative"] is True
    bands = U.apply_interval(fit, np.array([1.0]))
    assert bands[0]["lower"] == 0.0 and bands[0]["upper"] > 1.0
    assert U.apply_interval({"status": "unavailable"}, np.array([1.0])) is None
    assert U.apply_interval(None, np.array([1.0])) is None


def test_forecast_interval_widths_never_shrink_with_the_horizon():
    errors = {h: list(np.abs(RNG.normal(0, 1 + 0.1 * (10 - h), 40))) for h in range(1, 6)}
    fit = U.fit_forecast_interval(errors, 7, non_negative=True)
    q = fit["q_by_step"]
    assert len(q) == 7 and q == sorted(q)
    assert fit["pooled_steps"] == [6, 7]  # no errors seen at those steps: the pooled quantile
    assert U.fit_forecast_interval({1: [1.0]}, 3, True)["status"] == "unavailable"


# ---- calibration --------------------------------------------------------------------


def _overconfident(n: int, k: float = 3.0):
    """True probabilities p; the model reports sigmoid(k * logit(p)): right order, too sure."""
    p = RNG.uniform(0.05, 0.95, n)
    y = (RNG.uniform(size=n) < p).astype(int)
    raw = U._sigmoid(k * U._logit(p))
    return y, np.column_stack([1 - raw, raw])


def test_platt_scaling_improves_the_brier_score_on_unseen_rows():
    y, proba = _overconfident(6000)
    cal = U.fit_calibration(y[:3000], proba[:3000], [0, 1], y[3000:], proba[3000:])
    assert cal["status"] == "applied" and cal["method"] == "platt"
    assert cal["brier_oof_after"] < cal["brier_oof_before"]
    assert cal["brier_test_after"] < cal["brier_test_before"]
    out = U.apply_calibration(cal, proba[3000:])
    assert out.shape == proba[3000:].shape and np.allclose(out.sum(axis=1), 1.0)
    assert (out[:, 1] < proba[3000:, 1]).mean() > 0.4  # pulled back from the extremes too


def test_a_calibrated_model_is_left_alone():
    y, proba = _overconfident(4000, k=1.0)  # already honest
    cal = U.fit_calibration(y, proba, [0, 1])
    assert cal["status"] == "not_needed"
    assert np.array_equal(U.apply_calibration(cal, proba), proba)


def test_temperature_scaling_for_several_classes():
    n = 4000
    true = RNG.dirichlet([2, 2, 2], n)
    y = np.array([RNG.choice(3, p=p) for p in true])
    sharp = true**3
    sharp /= sharp.sum(axis=1, keepdims=True)  # over-confident
    cal = U.fit_calibration(y, sharp, [0, 1, 2])
    assert cal["status"] == "applied" and cal["method"] == "temperature"
    assert cal["temperature"] > 1.5
    assert np.allclose(U.apply_calibration(cal, sharp).sum(axis=1), 1.0)


def test_calibration_needs_enough_rows_and_both_classes():
    p = np.full((10, 2), 0.5)
    assert U.fit_calibration(np.zeros(10, int), p, [0, 1])["status"] == "unavailable"
    p = np.full((100, 2), 0.5)
    assert U.fit_calibration(np.zeros(100, int), p, [0, 1])["status"] == "unavailable"
    assert U.apply_calibration(None, p) is p


# ---- drift reference ----------------------------------------------------------------


def _trained_regression(n=1500):
    r = np.random.default_rng(1)
    df = pd.DataFrame({"a": r.normal(size=n), "b": r.normal(size=n),
                       "c": r.choice(["x", "y", "z"], n)})  # fmt: skip
    y = df.a * 3 + df.b + (df.c == "x") * 2 + r.normal(size=n)
    return df, y


@pytest.fixture(scope="module")
def reg():
    df, y = _trained_regression()
    return df, run_tabular(df, y, "regression", time_budget_s=60)


def test_psi_is_zero_for_the_same_data_and_large_for_a_shifted_one(reg):
    df, out = reg
    spec = out.reference["columns"]["a"]
    same = column_psi(spec, df["a"].sample(800, random_state=1))
    shifted = column_psi(spec, df["a"].sample(800, random_state=1) + 2.0)
    assert same < 0.05 and shifted > 0.25
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-9)


def test_reference_stores_summaries_never_rows(reg):
    _, out = reg
    ref = out.reference
    assert set(ref["columns"]) == {"a", "b", "c"} and ref["n"] > 1000
    assert ref["columns"]["c"]["kind"] == "categorical" and ref["columns"]["c"]["complete"]
    assert len(str(ref)) < 20_000  # a handful of bins and shares, not the data


def test_input_warnings_name_the_row_and_column(reg):
    _, out = reg
    feats = ["a", "b", "c"]
    rows = pd.DataFrame({"a": [0.0, 500.0, "oops"], "b": [0.0, 0.0, 0.0], "c": ["x", "x", "NEW"]})
    warns = input_warnings(out.reference, rows, feats, set(feats))
    codes = {(w["code"], w["row"], w["column"]) for w in warns}
    assert ("out_of_range", 1, "a") in codes
    assert ("invalid_value", 2, "a") in codes
    assert ("unseen_category", 2, "c") in codes
    absent = input_warnings(out.reference, rows[["a"]].reindex(columns=feats), feats, {"a"})
    assert any(w["code"] == "missing_feature" and "b" in w["message"] for w in absent)


# ---- what real training saves ---------------------------------------------------------


def test_regression_intervals_cover_the_test_rows(reg):
    _, out = reg
    unc = out.uncertainty
    assert unc["status"] == "applied" and unc["test_n"] >= 100
    assert 0.80 <= unc["test_coverage"] <= 0.97  # nominal 0.9, ± what 300 rows can show


def test_model_card_has_importances_baseline_curve_and_limitations(reg):
    _, out = reg
    card = out.card
    top = card["importances"]["features"][0]
    assert top["feature"] == "a" and top["importance"] > 0  # a drives the target most
    assert card["baseline"]["model"] < card["baseline"]["baseline"]  # MAE: lower is better
    pts = card["learning_curve"]["points"]
    assert [p["fraction"] for p in pts] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert pts[-1]["n_train"] > pts[0]["n_train"] and card["learning_curve"]["verdict"]
    assert any("learned from past data" in s for s in card["limitations"])


def test_binary_calibration_is_judged_on_training_rows_and_reported_on_test():
    r = np.random.default_rng(3)
    n = 2500
    df = pd.DataFrame({"a": r.normal(size=n), "b": r.normal(size=n)})
    y = pd.Series((df.a * 2 + r.normal(size=n) > 0).astype(int))
    out = run_tabular(df, y, "binary", time_budget_s=60)
    cal = out.uncertainty
    assert cal["status"] in ("applied", "not_needed")
    assert cal["brier_oof_after"] <= cal["brier_oof_before"] + 1e-9
    if cal["status"] == "applied":  # calibrating must not hurt on rows it never saw
        assert cal["brier_test_after"] <= cal["brier_test_before"] * 1.05
    assert out.reference["prediction"]["kind"] == "numeric"


def test_forecast_gets_stepwise_intervals_and_a_card():
    r = np.random.default_rng(5)
    ds = pd.date_range("2022-01-01", periods=300, freq="D")
    rows = [
        pd.DataFrame({"series": s, "ds": ds, "y": 50 + 8 * np.sin(np.arange(300) * 2 * np.pi / 7)
                      + r.normal(0, 1.5, 300)})
        for s in ("a", "b")
    ]  # fmt: skip
    out = run_forecast(pd.concat(rows, ignore_index=True), "D", 14)
    unc = out.uncertainty
    assert unc["status"] == "applied" and len(unc["q_by_step"]) == 14
    assert unc["q_by_step"] == sorted(unc["q_by_step"])
    assert unc["test_coverage"] >= 0.7
    assert out.card["importances"]["status"] == "unavailable"
    assert out.reference["status"] == "not_applicable"


# ---- explanations ---------------------------------------------------------------------


def test_treeshap_contributions_add_up_to_the_prediction():
    r = np.random.default_rng(2)
    n = 1200
    df = pd.DataFrame({"a": r.normal(size=n), "b": r.normal(size=n),
                       "c": r.choice(["x", "y"], n)})  # fmt: skip
    y = df.a * 4 + (df.c == "x") * 3 + r.normal(0, 0.1, n)
    out = run_tabular(df, y, "regression", time_budget_s=60)
    pipe = out.model
    if method_for(pipe) != "treeshap":  # another candidate won: force the LightGBM path
        from sklearn.pipeline import Pipeline

        from studio.ml.automl.candidates import BY_ID
        from studio.ml.features import FeatureConfig, build_preprocessor

        cfg = FeatureConfig.from_json(out.feature_config)
        pipe = Pipeline([("pre", build_preprocessor(cfg, "regression")),
                         ("model", BY_ID["lightgbm"].make("regression"))]).fit(df, y)  # fmt: skip
    rows = df.head(5)
    res = explain(
        pipe, rows, out.input_columns, classes=None, predicted=pipe.predict(rows), top_k=20
    )
    assert res["status"] == "available" and res["method"] == "treeshap"
    for e, pred in zip(res["explanations"], pipe.predict(rows), strict=True):
        total = e["base"] + sum(t["contribution"] for t in e["top"])
        assert total == pytest.approx(pred, abs=1e-3)
    one = res["explanations"][0]["top"]
    assert {t["feature"] for t in one} <= {"a", "b", "c"}  # one line per input column
    assert one[0]["feature"] in ("a", "c")


def test_linear_explanation_adds_up_and_unsupported_models_say_so(reg):
    df, out = reg
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import Pipeline

    from studio.ml.features import FeatureConfig, build_preprocessor
    from studio.ml.reference import build_reference

    cfg = FeatureConfig.from_json(out.feature_config)
    y = df.a * 3
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    steps = [("pre", build_preprocessor(cfg, "regression")),
             ("scale", StandardScaler(with_mean=False)), ("model", Ridge())]  # fmt: skip
    lin = Pipeline(steps).fit(df, y)
    ref = build_reference(df, cfg, task="regression", served=lin.predict(df), classes=None,
                          pipeline=lin)  # fmt: skip
    rows = df.head(4)
    res = explain(lin, rows, out.input_columns, classes=None, predicted=lin.predict(rows),
                  transformed_mean=ref["transformed_mean"], top_k=20)  # fmt: skip
    assert res["method"] == "linear"
    for e, pred in zip(res["explanations"], lin.predict(rows), strict=True):
        assert e["base"] + sum(t["contribution"] for t in e["top"]) == pytest.approx(pred, abs=1e-3)
    dummy = Pipeline([("pre", build_preprocessor(cfg, "regression")),
                      ("model", DummyRegressor())]).fit(df, y)  # fmt: skip
    no = explain(dummy, rows, out.input_columns, classes=None, predicted=dummy.predict(rows))
    assert no["status"] == "unavailable"
