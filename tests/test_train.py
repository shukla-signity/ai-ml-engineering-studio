import numpy as np
import pandas as pd
import pytest

from studio.ml.train import MIN_ROWS, TrainingError, train_model


def make_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, n)
    city = rng.choice(["a", "b", "c"], n)
    spend = age * 10 + (city == "a") * 200 + rng.normal(0, 20, n)
    return pd.DataFrame({"age": age, "city": city, "spend": spend, "big": spend > spend.mean()})


def test_regression_learns_signal():
    _, info = train_model(make_df(), "spend", "regression")
    assert info["metrics"]["r2"] > 0.8
    assert info["numeric_features"] == ["age"] or "age" in info["numeric_features"]
    assert "city" in info["categorical_features"]


def test_classification_metrics():
    _, info = train_model(make_df().drop(columns="spend"), "big", "classification")
    assert 0 <= info["metrics"]["accuracy"] <= 1


def test_missing_values_are_handled():
    df = make_df()
    df.loc[:30, "age"] = np.nan
    df.loc[:30, "city"] = None
    pipe, _ = train_model(df, "spend", "regression")
    assert len(pipe.predict(df.drop(columns="spend").head(3))) == 3


def test_errors_are_clear():
    df = make_df()
    with pytest.raises(TrainingError, match="not found"):
        train_model(df, "nope", "regression")
    with pytest.raises(TrainingError, match="at least"):
        train_model(df.head(MIN_ROWS - 1), "spend", "regression")
    with pytest.raises(TrainingError, match="numeric"):
        train_model(df, "city", "regression")
    with pytest.raises(TrainingError, match="2 distinct"):
        train_model(df.assign(const=1), "const", "classification")
    with pytest.raises(TrainingError, match="no feature"):
        train_model(df[["spend"]], "spend", "regression")


def test_entirely_empty_feature_column_is_dropped():
    df = make_df().assign(empty=np.nan, empty_text=None)
    pipe, info = train_model(df, "spend", "regression")
    assert "empty" not in info["numeric_features"] + info["categorical_features"]
    assert "empty_text" not in info["numeric_features"] + info["categorical_features"]
    assert info["metrics"]["r2"] > 0.8
