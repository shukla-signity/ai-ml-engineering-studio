"""AutoML for tabular tasks (binary, multiclass, regression).

Order of events, which is what keeps the numbers honest:
  1. drop exact duplicates, then cut the test set (grouped by entity when there is one);
  2. plan features from the *training* rows only;
  3. for every candidate, tune on cross-validation inside the training rows;
  4. choose the winner from CV scores, penalising a large train-vs-validation gap and
     preferring the simpler model when it is within one standard error;
  5. look at per-segment results from out-of-fold predictions (still no test data);
  6. fit the winner and score the untouched test set exactly once, then apply the gate.
"""

import resource
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.experimental import enable_halving_search_cv  # noqa: F401  (registers the class)
from sklearn.metrics import average_precision_score, make_scorer
from sklearn.model_selection import HalvingRandomSearchCV, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from studio.ml import modelcard, uncertainty
from studio.ml.automl import metrics as M
from studio.ml.automl import splits
from studio.ml.automl.candidates import BY_ID, SEED, Candidate, select_candidates, space_for
from studio.ml.features import FeatureConfig, build_preprocessor, plan_features
from studio.ml.reference import build_reference
from studio.ml.train import MIN_ROWS, TrainingError

# sklearn 1.10 renames LogisticRegression's C; the old name still works on every version
# this project supports, so keep it and silence the notice.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

Progress = Callable[[int, str], None]

HALVING_MIN_ROWS = 400  # smaller training sets use plain random search
N_SEARCH = 8  # hyper-parameter settings tried per candidate
GAP_TOLERANCE = 0.15  # train-vs-validation gap (relative) that is not penalised
GAP_PENALTY = 0.5
MIN_GAIN = 0.02  # a classifier must beat the baseline by this much on the test set
MIN_REGRESSION_GAIN = 0.05  # a regressor must cut the baseline's MAE by this share
MAX_SEGMENT_COLUMNS = 3
SEGMENT_TOP = 5
SEGMENT_MIN_ROWS = 30


@dataclass
class CandidateResult:
    id: str
    label: str
    status: str = "done"  # done | skipped | failed
    note: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    cv_score: float | None = None  # primary metric, higher is better (MAE is negated)
    cv_std: float | None = None
    train_score: float | None = None
    gap: float | None = None  # relative train-vs-validation gap
    adjusted: float | None = None  # cv_score minus the gap penalty
    fit_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    searched: str = ""  # halving | random | none
    rank: int | None = None
    selected: bool = False

    def view(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class Outcome:
    task: str
    primary_metric: str
    seed: int
    split: dict[str, Any]
    feature_config: dict[str, Any]
    candidates: list[CandidateResult]
    winner: str
    selection: dict[str, Any]
    segments: list[dict[str, Any]]
    test_metrics: dict[str, Any]
    baseline_test_metrics: dict[str, Any]
    gate: dict[str, Any]
    model: Any  # a fitted pipeline: raw feature columns in, predictions out
    classes: list[Any] | None
    input_columns: list[str]
    # The untouched test rows (features, target). Kept in memory only, so a retrained model's
    # challenger and the model in production can be scored on exactly the same rows. Never saved.
    holdout: tuple[pd.DataFrame, pd.Series] | None = None
    # What makes a prediction trustworthy; each is stored next to the model as its own file.
    uncertainty: dict[str, Any] | None = None  # calibration (classes) or interval (regression)
    reference: dict[str, Any] | None = None  # training-data summary for drift checks
    card: dict[str, Any] | None = None  # the model card


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux


def _pipeline(cfg: FeatureConfig, task: str, cand: Candidate) -> Pipeline:
    steps: list[tuple[str, Any]] = [("pre", build_preprocessor(cfg, task))]
    if cand.needs_scaling:
        steps.append(("scale", StandardScaler(with_mean=False)))  # keeps one-hot sparse
    steps.append(("model", cand.make(task)))
    return Pipeline(steps)


def _natural(metric: str, oriented: float) -> float:
    return oriented if M.PRIMARY[metric][1] else -oriented


def _plain(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


def _score_test(pipe: Pipeline, X, y, task: str, classes) -> dict[str, Any]:
    if task in ("binary", "multiclass"):
        return M.classification_metrics(y, pipe.predict_proba(X), classes)
    return M.regression_metrics(y, pipe.predict(X))


def _tune(cand: Candidate, pipe, X, y, groups, cv, scoring, task, tune: bool):
    """-> (best params, cv score, cv std, train score, how it was searched)."""
    space = space_for(cand, task) if tune else {}
    fit_kw = {"groups": groups} if groups is not None else {}
    if not space:
        res = cross_validate(
            pipe, X, y, groups=groups, cv=cv, scoring=scoring, return_train_score=True
        )
        return (
            {},
            res["test_score"].mean(),
            res["test_score"].std(),
            res["train_score"].mean(),
            "none",
        )
    common = dict(scoring=scoring, cv=cv, random_state=SEED, refit=False, return_train_score=True)
    if len(X) >= HALVING_MIN_ROWS:
        search = HalvingRandomSearchCV(
            pipe, space, n_candidates=N_SEARCH, factor=3, resource="n_samples", **common
        )
        how = "halving"
    else:
        search = RandomizedSearchCV(pipe, space, n_iter=N_SEARCH, **common)
        how = "random"
    search.fit(X, y, **fit_kw)
    i, r = search.best_index_, search.cv_results_
    params = {k.removeprefix("model__"): _plain(v) for k, v in search.best_params_.items()}
    return params, r["mean_test_score"][i], r["std_test_score"][i], r["mean_train_score"][i], how


def _gap(train: float, cv: float) -> float:
    """How much better the model looks on data it trained on, relative to its CV score."""
    return max(0.0, train - cv) / max(abs(cv), 1e-9)


def _choose(
    results: list[CandidateResult], metric: str, n_folds: int = 5
) -> tuple[CandidateResult, list[str]]:
    """Rank by adjusted score; among models within one standard error of the best, take
    the simplest. The baseline never wins: it is the yardstick."""
    pool = [r for r in results if r.status == "done" and r.id != "baseline"]
    if not pool:
        raise TrainingError("no candidate model could be trained on this data")
    pool.sort(key=lambda r: r.adjusted, reverse=True)
    for i, r in enumerate(pool, 1):
        r.rank = i
    best = pool[0]
    se = (best.cv_std or 0.0) / np.sqrt(n_folds)
    near = [r for r in pool if r.adjusted >= best.adjusted - se]
    pick = min(near, key=lambda r: (BY_ID[r.id].complexity, -r.adjusted))
    why = [
        f"{best.label} scored best: {metric} {_natural(metric, best.cv_score):.3f} in "
        f"cross-validation (adjusted {_natural(metric, best.adjusted):.3f})."
    ]
    if pick is not best:
        why.append(
            f"{pick.label} is within one standard error ({se:.3f}) of it and simpler, so it "
            "was chosen instead."
        )
    for r in pool:
        if r.gap and r.gap > GAP_TOLERANCE:
            why.append(
                f"{r.label} was penalised: it scores {r.gap:.0%} better on its training data "
                "than on held-out folds, a sign of over-fitting."
            )
    pick.selected = True
    return pick, why


def _segments(X, y: np.ndarray, oof: np.ndarray, cfg: FeatureConfig, task: str) -> list[dict]:
    """Per-segment quality of out-of-fold predictions for the biggest low-cardinality
    categorical columns. A segment is flagged weak when it does clearly worse than overall."""
    clf = task in ("binary", "multiclass")

    def score(m) -> float:
        return float((oof[m] == y[m]).mean()) if clf else float(np.abs(y[m] - oof[m]).mean())

    overall = score(np.ones(len(y), dtype=bool))
    out = []
    for col in cfg.onehot[:MAX_SEGMENT_COLUMNS]:
        text = X[col].astype(str)
        for val in text.value_counts().index[:SEGMENT_TOP]:
            m = (text == val).to_numpy()
            if m.sum() < SEGMENT_MIN_ROWS:
                continue
            s = score(m)
            weak = s < overall - 0.10 if clf else s > overall * 1.25
            out.append({
                "column": col, "value": str(val), "n": int(m.sum()),
                "metric": "accuracy" if clf else "mae", "value_score": s,
                "overall": overall, "weak": bool(weak),
            })  # fmt: skip
    return out


def _gate(task, metric, winner: CandidateResult, test, base_test, n_test) -> dict[str, Any]:
    """The promotion gate: plain checks over numbers, each with its threshold and reason."""
    checks = []

    def add(id_, ok, value, threshold, reason, bad=""):
        checks.append({"id": id_, "status": "pass" if ok else "fail", "value": value,
                       "threshold": threshold, "reason": reason + ("" if ok else bad)})  # fmt: skip

    val, base = test[metric], base_test[metric]
    if task == "regression":
        ratio = val / base if base else 1.0
        add("beats_baseline", ratio <= 1 - MIN_REGRESSION_GAIN, ratio, 1 - MIN_REGRESSION_GAIN,
            f"Test MAE is {val:.3g} against {base:.3g} for always predicting the median.",
            " The model is not clearly better than a constant guess.")  # fmt: skip
    else:
        add("beats_baseline", val >= base + MIN_GAIN, val - base, MIN_GAIN,
            f"Test {metric} is {val:.3f} against {base:.3f} for the baseline.",
            " The model does not clearly beat a trivial guess.")  # fmt: skip
    cv = _natural(metric, winner.cv_score)
    drop = (cv - val) if M.PRIMARY[metric][1] else (val - cv)
    tol = max(3 * (winner.cv_std or 0), 0.10 * abs(cv))
    add("generalises", drop <= tol, drop, tol,
        f"Cross-validation said {cv:.3f}; the untouched test set says {val:.3f}.",
        " The model does worse on new data than its tuning suggested.")  # fmt: skip
    add("test_size", n_test >= MIN_ROWS, n_test, MIN_ROWS, f"The test set has {n_test} rows.",
        " That is too few to judge a model.")  # fmt: skip
    return {"passed": all(c["status"] != "fail" for c in checks), "checks": checks}


def _extras(
    *, task, metric, best, cfg, scoring, classes, X_tr, y_tr, g_tr, cv, X_te, y_te, oof,
    oof_proba, test, base_test, segments, gate, split, seconds_left,
) -> dict[str, Any]:  # fmt: skip
    """Uncertainty, the drift reference and the model card. None of it can fail a run: a part
    that cannot be built says so instead."""
    clf = task in ("binary", "multiclass")
    try:
        if clf:
            te_proba = best.predict_proba(X_te)
            unc = uncertainty.fit_calibration(
                y_tr.to_numpy(), oof_proba, [_plain(c) for c in classes], y_te.to_numpy(), te_proba
            )
            served = uncertainty.apply_calibration(unc, oof_proba)
            ref_served = served[:, 1] if task == "binary" else np.asarray(classes)[served.argmax(1)]
        else:
            oof_f = oof.astype(float)
            unc = uncertainty.fit_interval(y_tr.to_numpy(), oof_f, y_te.to_numpy(),
                                           best.predict(X_te))  # fmt: skip
            ref_served = oof_f
    except Exception as exc:
        unc = uncertainty.unavailable(f"{type(exc).__name__}: {str(exc)[:120]}")
        ref_served = None
    try:
        if ref_served is None:
            raise ValueError("no out-of-fold predictions")
        reference = build_reference(
            X_tr, cfg, task=task, served=ref_served,
            classes=[_plain(c) for c in classes] if classes else None, pipeline=best,
        )  # fmt: skip
    except Exception as exc:
        reference = {"status": "unavailable", "reason": f"{type(exc).__name__}: {str(exc)[:120]}"}
    card = modelcard.build_card(
        task=task, metric=metric, seed=SEED, best=best, scoring=scoring, X_tr=X_tr, y_tr=y_tr,
        g_tr=g_tr, cv=cv, X_te=X_te, y_te=y_te, test=test, baseline=base_test,
        segments=segments, gate=gate, split=split, unc=None if clf else unc,
        calibration=unc if clf else None, seconds_left=seconds_left,
    )  # fmt: skip
    return {"uncertainty": unc, "reference": reference, "card": card}


def run_tabular(
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    *,
    groups: pd.Series | None = None,
    excluded: dict[str, dict[str, str]] | None = None,
    keep_out: tuple[str, ...] = (),
    progress: Progress = lambda p, m: None,
    time_budget_s: float = 900.0,
    cost_budget: float | None = None,
) -> Outcome:
    clf = task in ("binary", "multiclass")
    ok = y.notna()
    X, y = X[ok].reset_index(drop=True), y[ok].reset_index(drop=True)
    groups = None if groups is None else groups[ok].reset_index(drop=True)
    if len(y) < MIN_ROWS:
        raise TrainingError(f"need at least {MIN_ROWS} rows with a target value, got {len(y)}")
    if clf:
        if y.nunique() < 2:
            raise TrainingError("classification needs at least 2 distinct target values")
    elif not pd.api.types.is_numeric_dtype(y):
        raise TrainingError("regression needs a numeric target")

    X, y, groups, n_dups = splits.dedupe(X, y, groups)
    if len(y) < MIN_ROWS:
        raise TrainingError(f"only {len(y)} distinct rows remain after removing duplicates")
    tr, te = splits.holdout(X, y, groups, clf)
    X_tr, y_tr = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True)
    X_te, y_te = X.iloc[te].reset_index(drop=True), y.iloc[te].reset_index(drop=True)
    g_tr = None if groups is None else groups.iloc[tr].reset_index(drop=True)
    if clf and y_tr.nunique() < 2:
        raise TrainingError("the training split has only one class; the data is too small")

    try:
        cfg = plan_features(X_tr, excluded, keep_out=keep_out)
    except ValueError as exc:
        raise TrainingError(str(exc)) from exc
    metric = M.primary_metric(task, y_tr)
    scoring = M.PRIMARY[metric][0]
    k = splits.n_folds(y_tr, clf, len(y_tr))
    cv = splits.cv_splitter(y_tr, g_tr, clf, k)
    classes = sorted(y_tr.unique().tolist()) if clf else None
    if metric == "pr_auc":  # the positive class is the second one, as in the metrics report
        scoring = make_scorer(
            average_precision_score,
            response_method=("predict_proba", "decision_function"),
            pos_label=classes[1],
        )
    fit_kw = {"groups": g_tr} if g_tr is not None else {}

    extra = {} if cost_budget is None else {"cost_budget": cost_budget}
    cands, skipped = select_candidates(task, len(X_tr), len(cfg.input_columns), **extra)
    results = [CandidateResult(s["id"], s["id"], "skipped", s["reason"]) for s in skipped]
    started = time.monotonic()
    params_by_id: dict[str, dict] = {}
    for i, cand in enumerate(cands):
        progress(10 + int(75 * i / len(cands)), f"evaluating {cand.label}")
        res = CandidateResult(cand.id, cand.label)
        t0 = time.monotonic()
        over_budget = time.monotonic() - started > 0.8 * time_budget_s
        try:
            params, cvs, std, trs, how = _tune(
                cand, _pipeline(cfg, task, cand), X_tr, y_tr, g_tr, cv, scoring, task,
                tune=cand.kind != "baseline" and not over_budget,
            )  # fmt: skip
            if not all(np.isfinite([cvs, std, trs])):
                raise ValueError("scoring produced non-finite values")
            res.params, res.searched = params, how
            res.cv_score, res.cv_std, res.train_score = float(cvs), float(std), float(trs)
            res.gap = _gap(res.train_score, res.cv_score)
            penalty = GAP_PENALTY * max(0.0, res.gap - GAP_TOLERANCE) * abs(res.cv_score)
            res.adjusted = res.cv_score - penalty
            if over_budget and cand.kind != "baseline":
                res.note = "time budget reached: ran with default settings, no tuning"
            params_by_id[cand.id] = params
        except Exception as exc:  # one failing candidate must not sink the experiment
            res.status, res.note = "failed", f"{type(exc).__name__}: {str(exc)[:200]}"
        res.fit_seconds = round(time.monotonic() - t0, 3)
        res.peak_rss_mb = round(_rss_mb(), 1)
        results.append(res)

    winner, reasons = _choose(results, metric, k)
    by_id = {c.id: c for c in cands}

    progress(88, "checking segments")
    best = _pipeline(cfg, task, by_id[winner.id]).set_params(
        **{f"model__{k_}": v for k_, v in params_by_id[winner.id].items()}
    )
    oof = np.empty(len(y_tr), dtype=object)
    oof_proba = np.zeros((len(y_tr), len(classes))) if clf else None
    for a, b in cv.split(X_tr, y_tr, **fit_kw):
        fold = clone(best).fit(X_tr.iloc[a], y_tr.iloc[a])
        oof[b] = fold.predict(X_tr.iloc[b])
        if clf:
            seen = [classes.index(c) for c in fold.classes_]
            oof_proba[np.ix_(b, seen)] = fold.predict_proba(X_tr.iloc[b])
    y_arr = y_tr.to_numpy()
    segments = _segments(X_tr, y_arr, oof if clf else oof.astype(float), cfg, task)

    progress(94, "scoring the held-out test set")
    best.fit(X_tr, y_tr)
    test = _score_test(best, X_te, y_te, task, classes)
    base = _pipeline(cfg, task, by_id["baseline"]).fit(X_tr, y_tr)
    base_test = _score_test(base, X_te, y_te, task, classes)
    gate = _gate(task, metric, winner, test, base_test, len(y_te))
    weak = [s for s in segments if s["weak"]]
    if weak:
        w = weak[0]
        gate["checks"].append({
            "id": "segments", "status": "warn", "value": len(weak), "threshold": 0,
            "reason": f"{len(weak)} segment(s) do clearly worse than overall, e.g. "
            f"{w['column']} = {w['value']} ({w['metric']} {w['value_score']:.3f} vs "
            f"{w['overall']:.3f}).",
        })  # fmt: skip
    extras = _extras(
        task=task, metric=metric, best=best, cfg=cfg, scoring=scoring, classes=classes,
        X_tr=X_tr, y_tr=y_tr, g_tr=g_tr, cv=cv, X_te=X_te, y_te=y_te, oof=oof,
        oof_proba=oof_proba, test=test, base_test=base_test, segments=segments, gate=gate,
        split={"n_rows": len(X), "n_train": len(X_tr), "n_test": len(X_te),
               "grouped": groups is not None},
        seconds_left=time_budget_s - (time.monotonic() - started),
    )  # fmt: skip
    return Outcome(
        task=task,
        primary_metric=metric,
        seed=SEED,
        split={
            "n_rows": len(X),
            "n_train": len(X_tr),
            "n_test": len(X_te),
            "cv_folds": k,
            "duplicates_removed": n_dups,
            "grouped": groups is not None,
            "stratified": clf,
        },  # fmt: skip
        feature_config=cfg.to_json(),
        candidates=results,
        winner=winner.id,
        selection={
            "reasons": reasons,
            "skipped": skipped,
            "metric": metric,
            "gap_tolerance": GAP_TOLERANCE,
            "gap_penalty": GAP_PENALTY,
            "one_se_rule": True,
        },  # fmt: skip
        segments=segments,
        test_metrics=test,
        baseline_test_metrics=base_test,
        gate=gate,
        model=best,
        classes=[_plain(c) for c in classes] if classes else None,
        input_columns=cfg.input_columns,
        holdout=(X_te, y_te),
        **extras,
    )
