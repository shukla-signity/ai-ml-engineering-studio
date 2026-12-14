"""The monitor's rules, on hand-made logs. No database: ``analyze`` is a pure function."""

import numpy as np
import pandas as pd
import pytest

from studio.ml.automl.tabular import run_tabular
from studio.ml.monitor import Thresholds, analyze

TH = Thresholds(min_rows=100, min_actuals=30)
RNG = np.random.default_rng(11)


@pytest.fixture(scope="module")
def trained():
    n = 1500
    df = pd.DataFrame({"a": RNG.normal(size=n), "b": RNG.normal(size=n),
                       "c": RNG.choice(["x", "y", "z"], n)})  # fmt: skip
    y = df.a * 3 + df.b + RNG.normal(size=n)
    out = run_tabular(df, y, "regression", time_budget_s=60)
    meta = {"task_type": "regression", "metrics": {"mae": out.test_metrics["mae"]}}
    return df, out, meta


def logs(df, out, n=300, shift=0.0, actual_noise=None, missing=0.0, bad=0.0):
    rows = df.sample(n, random_state=3, replace=True).reset_index(drop=True).copy()
    rows["a"] = rows["a"] + shift
    out_rows = []
    pred = out.model.predict(rows)
    for i, r in rows.iterrows():
        f = {"a": float(r.a), "b": float(r.b), "c": r.c}
        if RNG.uniform() < missing:
            f["b"] = None
        if RNG.uniform() < bad:
            f["a"] = "n/a"
        act = None if actual_noise is None else float(pred[i] + RNG.normal(0, actual_noise))
        out_rows.append({"features": f, "prediction": {"value": float(pred[i])}, "actual": act})
    return out_rows


def kinds(res):
    return {(f["kind"], f["key"]): f["severity"] for f in res["findings"]}


def test_too_few_rows_is_reported_not_guessed(trained):
    df, out, meta = trained
    res = analyze(out.reference, meta, logs(df, out, n=40), TH)
    assert res["status"] == "insufficient_data" and res["drift"] is None and not res["findings"]
    assert res["report"]["needed"] == 100


def test_data_like_training_raises_nothing(trained):
    df, out, meta = trained
    res = analyze(out.reference, meta, logs(df, out, n=600), TH)
    assert res["status"] == "ok" and res["drift"] is False and res["findings"] == []
    assert all(f["level"] == "stable" for f in res["report"]["features"])


def test_a_shifted_feature_is_drift_and_recommends_retraining(trained):
    df, out, meta = trained
    res = analyze(out.reference, meta, logs(df, out, shift=2.5), TH)
    assert res["drift"] is True
    k = kinds(res)
    assert k[("drift", "a")] == "critical" and ("drift", "b") not in k
    assert ("prediction_shift", "") in k  # the model's own outputs moved with it
    assert k[("retrain_recommended", "")] == "warning"
    assert res["report"]["features"][0]["feature"] == "a"  # worst first


def test_a_small_shift_warns_without_declaring_drift(trained):
    df, out, meta = trained
    res = analyze(out.reference, meta, logs(df, out, n=800, shift=0.35), TH)
    a = next(f for f in res["report"]["features"] if f["feature"] == "a")
    assert 0.1 <= a["psi"] < 0.25 and res["drift"] is False
    assert kinds(res)[("drift", "a")] == "warning"
    assert ("retrain_recommended", "") not in kinds(res)


def test_missing_and_unreadable_inputs_are_input_quality_findings(trained):
    df, out, meta = trained
    res = analyze(out.reference, meta, logs(df, out, n=500, missing=0.4, bad=0.2), TH)
    k = kinds(res)
    assert ("input_quality", "b:missing") in k and ("input_quality", "a:invalid") in k


def test_live_error_is_compared_with_the_test_error(trained):
    df, out, meta = trained
    ok = analyze(out.reference, meta, logs(df, out, actual_noise=out.test_metrics["mae"]), TH)
    assert ok["report"]["performance"]["level"] in ("stable", "moderate")
    bad = analyze(out.reference, meta, logs(df, out, actual_noise=6 * out.test_metrics["mae"]), TH)
    perf = bad["report"]["performance"]
    assert perf["level"] == "high" and perf["ratio"] > 2
    assert kinds(bad)[("performance", "")] == "critical"
    assert ("retrain_recommended", "") in kinds(bad)  # a critical finding recommends retraining


def test_too_few_outcomes_means_no_error_verdict(trained):
    df, out, meta = trained
    rows = logs(df, out, n=300)
    for r in rows[:10]:
        r["actual"] = 1.0
    perf = analyze(out.reference, meta, rows, TH)["report"]["performance"]
    assert perf == {"status": "insufficient_data", "n": 10, "needed": 30}


def test_classification_accuracy_drop_and_forecast_wape():
    meta = {"task_type": "binary", "metrics": {"accuracy": 0.9}}
    rows = [{"features": {}, "prediction": {"label": 1, "probability": 0.8},
             "actual": 1 if i % 2 else 0} for i in range(200)]  # fmt: skip
    res = analyze(None, meta, rows, TH)
    perf = res["report"]["performance"]
    assert perf["metric"] == "accuracy" and perf["live"] == pytest.approx(0.5)
    assert perf["level"] == "high" and "note" in res["report"]  # no reference: error only

    fmeta = {"task_type": "forecast", "metrics": {"wape": 0.10}}
    frows = [{"features": {"series": "a"}, "prediction": {"value": 100.0}, "actual": 130.0}
             for _ in range(120)]  # fmt: skip
    f = analyze({"status": "not_applicable"}, fmeta, frows, TH)
    assert f["report"]["performance"]["metric"] == "wape"
    assert f["report"]["performance"]["level"] == "high" and f["drift"] is None
