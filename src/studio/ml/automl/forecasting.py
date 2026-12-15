"""AutoML for forecasting.

Periods are cut in time order: test = the last ``horizon`` periods, validation = the
``horizon`` before them, training = everything earlier. Candidates are fitted on training
and judged by how well they forecast the validation block from the end of training; the
winner is refitted on training + validation and forecasts the test block once.
statsmodels ETS from the plan is left out until that dependency is added.
"""

import time
from collections.abc import Callable

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from studio.ml import uncertainty as unc_mod
from studio.ml.automl import metrics as M
from studio.ml.automl import splits
from studio.ml.automl.candidates import SEED
from studio.ml.automl.forecast_model import (
    SEASON,
    ForecastModel,
    baseline_forecast,
    feature_columns,
    model_forecast,
)
from studio.ml.automl.tabular import (
    CandidateResult,
    Outcome,
    _rss_mb,
)
from studio.ml.features.forecast import SERIES, supervised_frame
from studio.ml.modelcard import forecast_card
from studio.ml.train import TrainingError

Progress = Callable[[int, str], None]
NEAR_BEST = 0.05  # a simpler model within 5% (relative) of the best validation WAPE wins
MIN_GAIN = 0.05
LABELS = {
    "naive": "Naive (repeat the last value)",
    "seasonal_naive": "Seasonal naive (repeat the last season)",
    "ridge_lags": "Ridge regression on lags",
    "lightgbm_lags": "LightGBM on lags",
}
COMPLEXITY = {"naive": 0, "seasonal_naive": 1, "ridge_lags": 2, "lightgbm_lags": 3}


def _ridge(alpha: float) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scale", StandardScaler()), ("model", Ridge(alpha=alpha))])  # fmt: skip


def _lgbm(leaves: int, lr: float) -> LGBMRegressor:
    return LGBMRegressor(n_estimators=200, num_leaves=leaves, learning_rate=lr, min_child_samples=5,
                         random_state=SEED, n_jobs=1, verbose=-1)  # fmt: skip


GRIDS = {
    "ridge_lags": [{"alpha": a} for a in (1.0, 10.0, 100.0)],
    "lightgbm_lags": [{"leaves": 8, "lr": 0.05}, {"leaves": 31, "lr": 0.1}],
}
MAKERS = {"ridge_lags": lambda p: _ridge(p["alpha"]), "lightgbm_lags": lambda p: _lgbm(**p)}


def _fit(algo: str, params: dict, history: pd.DataFrame, freq: str) -> ForecastModel:
    if algo in ("naive", "seasonal_naive"):
        return ForecastModel(algo, freq, 0, history)
    cols = feature_columns(history, freq)
    X, y = supervised_frame(history, freq, step=1)
    est = MAKERS[algo](params).fit(X[cols], y)
    return ForecastModel(algo, freq, 0, history, est, cols)


def _predict(model: ForecastModel, history: pd.DataFrame, freq: str, steps: int) -> pd.DataFrame:
    if model.algorithm in ("naive", "seasonal_naive"):
        return baseline_forecast(history, freq, steps, model.algorithm == "seasonal_naive")
    return model_forecast(model.estimator, model.columns, history, freq, steps)


def _score(actual: pd.DataFrame, fc: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    j = actual.merge(fc, on=[SERIES, "ds"], suffixes=("", "_hat"))
    return j, M.wape(j["y"], j["y_hat"])


BACKTEST_ORIGINS = 8
MIN_BACKTEST_HISTORY = 20


def _forecast_interval(algo, params, trainval, frame, freq, horizon, test_join, **_):
    """Interval half-widths per forecast step from rolling-origin back-tests on the periods
    before the test block: forecast ``horizon`` periods from an earlier cut, compare with what
    happened. The test block is only used afterwards, to report coverage honestly."""
    try:
        dates = sorted(trainval["ds"].unique())
        errors: dict[int, list[float]] = {}
        for k in range(1, BACKTEST_ORIGINS + 1):
            end = len(dates) - k * horizon
            if end < MIN_BACKTEST_HISTORY:
                break
            hist = trainval[trainval["ds"].isin(dates[:end])]
            actual = trainval[trainval["ds"].isin(dates[end : end + horizon])]
            try:
                fc = _predict(_fit(algo, params, hist, freq), hist, freq, horizon)
            except Exception:
                continue
            joined = actual.merge(fc, on=[SERIES, "ds"], suffixes=("", "_hat"))
            for step, err in zip(
                joined["step"], (joined["y"] - joined["y_hat"]).abs(), strict=True
            ):
                errors.setdefault(int(step), []).append(float(err))
        return unc_mod.fit_forecast_interval(
            errors, horizon, bool((frame["y"] >= 0).all()),
            test_join["y"].to_numpy(), test_join["y_hat"].to_numpy(), test_join["step"].to_numpy(),
        )  # fmt: skip
    except Exception as exc:
        return unc_mod.unavailable(f"{type(exc).__name__}: {str(exc)[:120]}")


def run_forecast(
    frame: pd.DataFrame,
    freq: str,
    horizon: int,
    *,
    progress: Progress = lambda p, m: None,
) -> Outcome:
    """``frame`` is a regular series table: columns series, ds, y."""
    try:
        parts = splits.chronological(pd.DatetimeIndex(frame["ds"]), horizon)
    except ValueError as exc:
        raise TrainingError(str(exc)) from exc
    train = frame[frame["ds"].isin(parts["train"])]
    val = frame[frame["ds"].isin(parts["validation"])]
    test = frame[frame["ds"].isin(parts["test"])]
    trainval = frame[frame["ds"].isin(parts["train"].append(parts["validation"]))]
    season_ok = parts["train"].size >= 2 * SEASON[freq]

    plan = [("naive", {}), *([("seasonal_naive", {})] if season_ok else [])]
    for algo, grid in GRIDS.items():
        plan += [(algo, p) for p in grid]
    results: dict[str, CandidateResult] = {}
    skipped = []
    if not season_ok:
        skipped.append({"id": "seasonal_naive", "reason": "not enough history for two full "
                        f"seasons of {SEASON[freq]} periods"})  # fmt: skip
        results["seasonal_naive"] = CandidateResult(
            "seasonal_naive", LABELS["seasonal_naive"], "skipped", skipped[0]["reason"]
        )
    wapes: dict[str, tuple[float, dict]] = {}
    for i, (algo, params) in enumerate(plan):
        progress(10 + int(70 * i / len(plan)), f"evaluating {LABELS[algo]}")
        res = results.setdefault(algo, CandidateResult(algo, LABELS[algo], searched="grid"))
        t0 = time.monotonic()
        try:
            model = _fit(algo, params, train, freq)
            _, w = _score(val, _predict(model, train, freq, horizon))
            if algo not in wapes or w < wapes[algo][0]:
                wapes[algo] = (w, params)
        except Exception as exc:
            res.status, res.note = "failed", f"{type(exc).__name__}: {str(exc)[:200]}"
        res.fit_seconds = round(res.fit_seconds + time.monotonic() - t0, 3)
        res.peak_rss_mb = round(_rss_mb(), 1)
    for algo, (w, params) in wapes.items():
        r = results[algo]
        r.params, r.cv_score, r.adjusted = params, -w, -w  # oriented: higher is better
        r.searched = "none" if algo.endswith("naive") else "grid"

    pool = {a: w for a, (w, _) in wapes.items()}
    base_id = min((a for a in pool if a.endswith("naive")), key=pool.get)
    contenders = {a: w for a, w in pool.items() if not a.endswith("naive")}
    if not contenders:
        raise TrainingError("no forecasting model could be trained on this data")
    best_w = min(contenders.values())
    near = [a for a, w in contenders.items() if w <= best_w * (1 + NEAR_BEST)]
    winner = min(near, key=lambda a: (COMPLEXITY[a], contenders[a]))
    for rank, a in enumerate(sorted(contenders, key=contenders.get), 1):
        results[a].rank = rank
    results[winner].selected = True
    reasons = [
        f"On the validation block, {LABELS[winner]} forecast with WAPE "
        f"{contenders[winner]:.3f}; the best baseline ({LABELS[base_id]}) scored "
        f"{pool[base_id]:.3f}."
    ]
    if winner != min(contenders, key=contenders.get):
        reasons.append("A simpler model within 5% of the best was chosen over a more complex one.")

    progress(88, "scoring the held-out test periods")
    params = wapes[winner][1]
    final = _fit(winner, params, trainval, freq)
    final.horizon = horizon
    fc = _predict(final, trainval, freq, horizon)
    j, test_wape = _score(test, fc)
    step = j.groupby(SERIES, sort=False).cumcount().to_numpy() + 1
    base_model = _fit(base_id, {}, trainval, freq)
    bj, base_wape = _score(test, _predict(base_model, trainval, freq, horizon))
    bstep = bj.groupby(SERIES, sort=False).cumcount().to_numpy() + 1
    test_m = M.forecast_metrics(j["y"].to_numpy(), j["y_hat"].to_numpy(), step, base_wape)
    base_m = M.forecast_metrics(bj["y"].to_numpy(), bj["y_hat"].to_numpy(), bstep)

    val_wape = contenders[winner]
    checks = []

    def add(id_, ok, value, threshold, reason, bad):
        checks.append({"id": id_, "status": "pass" if ok else "fail", "value": value,
                       "threshold": threshold, "reason": reason + ("" if ok else bad)})  # fmt: skip

    base_name = LABELS[base_id].split(" (")[0].lower()
    add("beats_baseline", test_wape <= base_wape * (1 - MIN_GAIN),
        test_wape / base_wape if base_wape else None, 1 - MIN_GAIN,
        f"Test WAPE is {test_wape:.3f} against {base_wape:.3f} for {base_name}.",
        " The model does not clearly beat a simple rule.")  # fmt: skip
    tol = max(0.10 * val_wape, 0.05)
    add("generalises", test_wape - val_wape <= tol, test_wape - val_wape, tol,
        f"Validation WAPE was {val_wape:.3f}; the untouched test periods give {test_wape:.3f}.",
        " Worse than tuning suggested.")  # fmt: skip
    unc = _forecast_interval(winner, params, trainval, frame, freq, horizon, j)
    # The saved model forecasts forward from the true end of the data.
    final.history = frame[[SERIES, "ds", "y"]].reset_index(drop=True)
    return Outcome(
        task="forecast",
        primary_metric="wape",
        seed=SEED,
        split={
            "periods": {k: int(len(v)) for k, v in parts.items()},
            "horizon": horizon,
            "freq": freq,
            "series": int(frame[SERIES].nunique()),
            "test_starts": str(parts["test"][0].date()),
        },  # fmt: skip
        feature_config={"lags": "default for freq", "freq": freq},
        candidates=list(results.values()),
        winner=winner,
        selection={
            "reasons": reasons,
            "skipped": skipped,
            "metric": "wape",
            "baseline": base_id,
            "validation_wape": val_wape,
        },  # fmt: skip
        segments=[],
        test_metrics=test_m,
        baseline_test_metrics=base_m,
        gate={"passed": all(c["status"] != "fail" for c in checks), "checks": checks},
        model=final,
        classes=None,
        input_columns=[],
        uncertainty=unc,
        reference={
            "status": "not_applicable",
            "reason": "forecasts have no input columns to compare with",
        },
        card=forecast_card(
            metric="wape", test=test_m, baseline=base_m, split={}, gate={"checks": checks}, unc=unc
        ),
    )
