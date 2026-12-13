"""Train one model on a DataFrame. Phase 1: the user picks target and task.

Phase 5 replaces the user's choice with task framing, readiness checks and
model selection across several candidates.
"""

from typing import Literal

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

Task = Literal["classification", "regression"]
MIN_ROWS = 20


class TrainingError(ValueError):
    """The data or request can't be trained on; the message is safe to show a user."""


def train_model(df: pd.DataFrame, target: str, task: Task) -> tuple[Pipeline, dict]:
    if target not in df.columns:
        raise TrainingError(f"target column '{target}' not found")
    df = df.dropna(subset=[target])
    if len(df) < MIN_ROWS:
        raise TrainingError(f"need at least {MIN_ROWS} rows with a target value, got {len(df)}")

    X, y = df.drop(columns=[target]), df[target]
    X = X.dropna(axis=1, how="all")  # an entirely empty column carries no information
    if X.shape[1] == 0:
        raise TrainingError("dataset has no feature columns besides the target")

    if task == "regression":
        if not pd.api.types.is_numeric_dtype(y):
            raise TrainingError("regression needs a numeric target")
    elif y.nunique() < 2:
        raise TrainingError("classification needs at least 2 distinct target values")

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    estimator = (
        RandomForestRegressor(n_estimators=100, random_state=42)
        if task == "regression"
        else RandomForestClassifier(n_estimators=100, random_state=42)
    )
    pipe = Pipeline([("pre", pre), ("model", estimator)])

    stratify = None
    if task == "classification" and y.value_counts().min() >= 2:
        stratify = y
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)

    if task == "regression":
        metrics = {
            "mae": float(mean_absolute_error(y_te, pred)),
            "r2": float(r2_score(y_te, pred)),
        }
    else:
        metrics = {
            "accuracy": float(accuracy_score(y_te, pred)),
            "f1_macro": float(f1_score(y_te, pred, average="macro")),
        }
    info = {
        "target": target,
        "task": task,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "metrics": metrics,
    }
    return pipe, info
