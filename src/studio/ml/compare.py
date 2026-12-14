"""Champion vs challenger: score the model that is in production on the *new* model's held-out
test rows, with the same metric, and say who is ahead.

The comparison is stored on the new version (``experiments.comparison``). It names the champion
it was made against, so it is only trusted for promotion while that model is still the one in
production. A comparison that cannot be made says so and why; it is never faked.

Known bias, stated in ADR 0011: the test rows are drawn from the whole new dataset, so some of
them were part of the champion's own training data. That flatters the champion, so a challenger
that wins here has won against a slightly optimistic score.
"""

from typing import Any

import pandas as pd

from studio.ml.automl import metrics as M
from studio.ml.automl.tabular import Outcome, _score_test


def _not_comparable(champion: dict[str, Any], reason: str) -> dict[str, Any]:
    return {"status": "not_comparable", "reason": reason, "champion": champion}


def compare_to_champion(
    outcome: Outcome,
    champion_pipeline: Any,
    champion_meta: dict[str, Any],
    champion_ref: dict[str, Any],
) -> dict[str, Any]:
    """``champion_ref`` is {"model_id", "version"}; ``champion_meta`` is its ``meta.json``."""
    ref = dict(champion_ref)
    if outcome.holdout is None:
        return _not_comparable(ref, "this kind of model has no shared held-out test rows")
    if champion_meta.get("task_type") != outcome.task:
        return _not_comparable(
            ref, f"the production model is a {champion_meta.get('task_type')} model, "
            f"this one is {outcome.task}"
        )  # fmt: skip
    X_te, y_te = outcome.holdout
    features = list(champion_meta.get("numeric_features", [])) + list(
        champion_meta.get("categorical_features", [])
    )
    missing = [c for c in features if c not in X_te.columns]
    if missing:
        return _not_comparable(
            ref, "the production model needs columns this model does not have: "
            + ", ".join(missing[:5])
        )  # fmt: skip
    classification = outcome.task in ("binary", "multiclass")
    classes = champion_meta.get("classes")
    if classification and [str(c) for c in classes or []] != [
        str(c) for c in outcome.classes or []
    ]:
        return _not_comparable(ref, "the two models were trained on different sets of classes")
    X = X_te[features].copy()
    for col in champion_meta.get("numeric_features", []):
        X[col] = pd.to_numeric(X[col], errors="coerce")
    try:
        champ = _score_test(champion_pipeline, X, y_te, outcome.task, classes)
    except Exception as exc:  # an old or odd model must not sink the new one's training
        why = f"the production model could not score these rows ({type(exc).__name__})"
        return _not_comparable(ref, why)

    metric = outcome.primary_metric
    if metric not in champ or metric not in outcome.test_metrics:
        return _not_comparable(ref, f"the metric {metric} could not be computed for both models")
    new_score, old_score = float(outcome.test_metrics[metric]), float(champ[metric])
    delta = M.oriented(metric, new_score) - M.oriented(metric, old_score)
    higher = M.PRIMARY[metric][1]
    verdict = "better than" if delta > 0 else "the same as" if delta == 0 else "worse than"
    return {
        "status": "compared",
        "metric": metric,
        "higher_is_better": higher,
        "n_test": len(y_te),
        "champion": {**ref, "score": old_score},
        "challenger": {"score": new_score},
        "delta": delta,  # positive = the new model is ahead, whichever way the metric points
        "challenger_not_worse": delta >= 0,
        "note": f"On the same {len(y_te)} test rows the new model's {metric} is {new_score:.4g} "
        f"against {old_score:.4g}: {verdict} the production model.",
    }
