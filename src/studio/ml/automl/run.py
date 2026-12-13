"""Turn "what to predict" into a modelling table, then hand it to the right engine.

The request is either a ``TaskSpec`` or the older (target, task) pair, where task is
"classification" or "regression". Both end in the same engines.
"""

from collections.abc import Callable

import pandas as pd

from studio.ml.automl.forecasting import run_forecast
from studio.ml.automl.tabular import Outcome, run_tabular
from studio.ml.features.entity import rfm_features
from studio.ml.features.forecast import resample_series
from studio.ml.recipes import RECIPES
from studio.ml.taskspec import RecipeRef, TaskSpec
from studio.ml.train import TrainingError

Progress = Callable[[int, str], None]


def spec_from_legacy(df: pd.DataFrame, target: str, task: str) -> TaskSpec:
    """The older request shape, as a spec. 'classification' becomes binary or multiclass
    depending on how many values the target has."""
    if target not in df.columns:
        raise TrainingError(f"target column '{target}' not found")
    if task == "regression":
        return TaskSpec(task="regression", target=target)
    n = df[target].nunique(dropna=True)
    return TaskSpec(task="binary" if n == 2 else "multiclass", target=target)


def _recipe_table(df: pd.DataFrame, spec: TaskSpec, ref: RecipeRef):
    """Labels from the recipe, features from the rows up to its cutoff: no feature sees
    the window the label describes. One row per entity."""
    recipe = RECIPES[ref.id]
    try:
        lab = recipe.run(df, ref.params)
    except ValueError as exc:
        raise TrainingError(str(exc)) from exc
    p = recipe.parse(ref.params)
    entity = p.entity_column
    feats = rfm_features(
        df, entity, p.time_column, lab.cutoff,
        amount_column=spec.amount_column,
        product_column=getattr(p, "product_column", None),
    )  # fmt: skip
    table = lab.labels.set_index(entity).join(feats, how="inner")
    if table.empty:
        raise TrainingError("no entity has activity before the cutoff date")
    y = table.pop("label")
    return table.reset_index(drop=True), y.reset_index(drop=True)


def run_experiment(
    df: pd.DataFrame,
    spec: TaskSpec,
    *,
    excluded: dict[str, dict[str, str]] | None = None,
    progress: Progress = lambda p, m: None,
    time_budget_s: float = 900.0,
) -> Outcome:
    if spec.task == "forecast":
        ref = spec.label_recipe
        if ref is not None:
            p = RECIPES[ref.id].parse(ref.params)
            time_col, value, freq, horizon = p.time_column, p.value_column, p.freq, p.horizon
        else:
            time_col, value, freq, horizon = spec.time_column, spec.target, spec.freq, spec.horizon
        try:
            frame = resample_series(df, time_col, value, freq, spec.series_id)
        except ValueError as exc:
            raise TrainingError(str(exc)) from exc
        return run_forecast(frame, freq, horizon, progress=progress)

    if spec.label_recipe is not None:
        X, y = _recipe_table(df, spec, spec.label_recipe)
        return run_tabular(X, y, spec.task, progress=progress, time_budget_s=time_budget_s)

    if spec.target not in df.columns:
        raise TrainingError(f"target column '{spec.target}' not found")
    keep_out = tuple(c for c in (spec.time_column, spec.entity_column) if c)
    X = df.drop(columns=[spec.target])
    groups = df[spec.entity_column] if spec.entity_column else None
    return run_tabular(
        X, df[spec.target], spec.task, groups=groups, excluded=excluded, keep_out=keep_out,
        progress=progress, time_budget_s=time_budget_s,
    )  # fmt: skip
