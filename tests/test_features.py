"""Feature engineering and its leakage guarantees."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from studio.ml.features import FeatureConfig, build_preprocessor, plan_features
from studio.ml.features.entity import rfm_features
from studio.ml.features.forecast import (
    SERIES,
    lag_features,
    recursive_forecast,
    resample_series,
    supervised_frame,
)
from studio.ml.recipes import RECIPES


def tab(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 70, n).astype(float),
            "city": rng.choice(["a", "b", "c"], n),
            "sku": rng.choice([f"s{i}" for i in range(40)], n),
            "price": [f"${x:,.2f}" for x in rng.uniform(1, 999, n)],
            "signup": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%d/%m/%Y"),
            "const": 1,
            "empty": np.nan,
        }
    )


def test_plan_assigns_each_column_a_role():
    cfg = plan_features(tab(), {"age": {"reason": "identifier"}}, keep_out=("city",))
    assert cfg.excluded["age"] == "identifier" and "city" in cfg.excluded
    assert cfg.excluded["const"] == "constant" and cfg.excluded["empty"] == "empty"
    assert cfg.numeric_text == ["price"] and list(cfg.dates) == ["signup"]
    assert cfg.target_encoded == ["sku"] and cfg.dates["signup"] == "day_first"


def test_preprocessor_roundtrips_through_json_and_handles_unseen_and_missing():
    X, y = tab(), np.random.default_rng(1).integers(0, 2, 300)
    cfg = plan_features(X)
    cfg = FeatureConfig.from_json(cfg.to_json())  # what is stored with the model
    pre = build_preprocessor(cfg).fit(X, y)
    new = X.head(3).copy()
    new.loc[0, "city"] = "never-seen"
    new.loc[1, "age"] = np.nan
    new.loc[2, "signup"] = None
    out = pre.transform(new)
    assert out.shape[0] == 3 and not np.isnan(out).any()
    assert "signup_dow" in pre.get_feature_names_out()


def test_date_order_is_fixed_at_fit_time():
    X = pd.DataFrame({"d": ["01/02/2024", "25/02/2024", "03/03/2024"] * 5, "v": range(15)})
    cfg = plan_features(X)
    pre = build_preprocessor(cfg).fit(X)
    one = pre.transform(pd.DataFrame({"d": ["03/04/2024"], "v": [1]}))  # ambiguous alone
    month = one[0, list(pre.get_feature_names_out()).index("d_month")]
    assert month == 4  # day first, as in the training data


def test_target_encoding_does_not_leak_the_label():
    """With pure-noise labels, a high-cardinality encoding must not 'learn' them."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"k": [f"id{i}" for i in range(400)], "a": rng.normal(size=400)})
    y = rng.integers(0, 2, 400)
    cfg = FeatureConfig(numeric=["a"], target_encoded=["k"])
    pre = build_preprocessor(cfg).fit(X, y)
    enc = pre.fit_transform(X, y)[:, -1]  # unique keys: encoding must not equal the label
    assert abs(np.corrcoef(enc, y)[0, 1]) < 0.3


# ---- entity / RFM -------------------------------------------------------------------------


def tx():
    rows = [("c1", "2024-01-05", 10, "p"), ("c1", "2024-02-01", 30, "q"),
            ("c2", "2024-01-10", 5, "p"), ("c2", "2024-03-20", 99, "p"),
            ("c3", "2024-03-25", 7, "p")]  # fmt: skip
    return pd.DataFrame(rows, columns=["cust", "when", "amt", "prod"])


def test_rfm_uses_only_rows_up_to_the_cutoff():
    cutoff = pd.Timestamp("2024-02-15")
    f = rfm_features(tx(), "cust", "when", cutoff, "amt", "prod")
    assert set(f.index) == {"c1", "c2"}  # c3 has no activity yet
    assert f.loc["c2", "frequency"] == 1 and f.loc["c2", "monetary"] == 5  # not the 99
    assert f.loc["c1", "recency_days"] == 14 and f.loc["c1", "n_products"] == 2


def test_rfm_ignores_the_future_entirely():
    cutoff = pd.Timestamp("2024-02-15")
    a = rfm_features(tx(), "cust", "when", cutoff, "amt")
    future = tx().assign(amt=lambda d: d.amt.where(d.when <= "2024-02-15", 10**9))
    pd.testing.assert_frame_equal(a, rfm_features(future, "cust", "when", cutoff, "amt"))


def test_churn_recipe_labels_from_the_window_after_the_cutoff():
    res = RECIPES["inactivity_churn"].run(
        tx(), {"entity_column": "cust", "time_column": "when", "window_days": 40}
    )
    assert res.cutoff == pd.Timestamp("2024-02-14 00:00")
    lab = res.labels.set_index("cust")["label"].to_dict()
    assert lab == {"c1": 0 + 1, "c2": 0}  # c1 silent after the cutoff, c2 bought again
    assert "c3" not in lab  # not yet a customer at the cutoff


def test_recipe_rejects_bad_params():
    with pytest.raises(ValueError, match="window_days"):
        RECIPES["inactivity_churn"].parse(
            {"entity_column": "a", "time_column": "b", "window_days": 0}
        )


# ---- forecast ----------------------------------------------------------------------------


def sales(days=120):
    d = pd.date_range("2024-01-01", periods=days, freq="D")
    return pd.DataFrame({"day": d.strftime("%Y-%m-%d"), "units": np.arange(days) % 7 + 1.0,
                         "store": ["x", "y"] * (days // 2)})  # fmt: skip


def test_resample_fills_gaps_and_separates_series():
    df = sales().drop(index=[10, 11, 12])
    s = resample_series(df, "day", "units", "D", series_id="store")
    assert set(s[SERIES]) == {"x", "y"}
    for _, g in s.groupby(SERIES):
        assert g["ds"].diff().dropna().eq(pd.Timedelta(days=1)).all()


def test_lag_features_never_see_the_current_or_future_value():
    s = resample_series(sales(), "day", "units", "D")
    base = lag_features(s, "D")
    tampered = s.copy()
    tampered.loc[tampered["ds"] >= "2024-03-01", "y"] = 10**6  # rewrite the future
    after = lag_features(tampered, "D")
    cut = base["ds"] <= "2024-03-01"  # row at 03-01 uses only values before it
    pd.testing.assert_frame_equal(
        base[cut].reset_index(drop=True), after[cut].reset_index(drop=True)
    )


def test_supervised_labels_are_strictly_after_their_features():
    s = resample_series(sales(), "day", "units", "D", series_id="store")
    X, y = supervised_frame(s, "D", step=3)
    assert (X["target_ds"] > X["ds"]).all() and len(X) == len(y)
    # label really is the value 3 periods on
    row = X.iloc[0]
    truth = s[(s[SERIES] == row[SERIES]) & (s["ds"] == row["target_ds"])]["y"].iloc[0]
    assert y.iloc[0] == truth


def test_a_model_trained_on_step_zero_learns_what_recursive_forecasting_asks():
    # recursive_forecast gives the features of period T (lags up to T-1, calendar of T) and
    # wants y[T]; training pairs must therefore be (features of T, y[T]).
    s = resample_series(sales(), "day", "units", "D")
    X, y = supervised_frame(s, "D", step=0)
    assert (X["target_ds"] == X["ds"]).all()
    row = X.dropna(subset=["lag_1"]).iloc[3]
    prev = s[s["ds"] == row["ds"] - pd.Timedelta(days=1)]["y"].iloc[0]
    assert row["lag_1"] == prev
    assert y[X.index == row.name].iloc[0] == s[s["ds"] == row["ds"]]["y"].iloc[0]


def test_a_lag_model_forecasts_the_next_value_of_a_straight_line_not_the_one_after():
    from studio.ml.automl import forecasting

    ds = pd.date_range("2024-01-01", periods=120, freq="D")
    s = pd.DataFrame({SERIES: "all", "ds": ds, "y": 10.0 * np.arange(120)})
    model = forecasting._fit("ridge_lags", {"alpha": 1e-6}, s, "D")
    nxt = forecasting._predict(model, s, "D", 1)
    assert abs(nxt["y"].iloc[0] - 1200.0) < 3  # the last value is 1190; the next is 1200


def test_recursive_forecast_extends_history_period_by_period():
    s = resample_series(sales(), "day", "units", "D")
    cols = ["lag_1", "lag_7"]
    out = recursive_forecast(lambda f: f["lag_7"].to_numpy(), s, "D", 10, cols)
    assert len(out) == 10 and out["ds"].is_monotonic_increasing
    assert out["ds"].iloc[0] == s["ds"].max() + pd.Timedelta(days=1)
    assert out["y"].notna().all()  # weekly pattern carried forward


def test_pipeline_wraps_features_and_model():
    from sklearn.linear_model import LogisticRegression

    X = tab()
    y = (X["age"] > 40).astype(int)
    cfg = plan_features(X, keep_out=("age",))
    pipe = Pipeline([("pre", build_preprocessor(cfg)), ("m", LogisticRegression(max_iter=500))])
    assert pipe.fit(X, y).predict(X).shape == (len(X),)
