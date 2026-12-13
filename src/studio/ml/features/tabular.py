"""Tabular features, planned once from the data and rebuilt identically at predict time.

``plan_features`` looks at the training frame and returns a ``FeatureConfig`` (plain JSON,
stored with the model). ``build_preprocessor`` turns that config into an sklearn
transformer, so inference never re-decides anything from the data it is handed.
"""

import re
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

from studio.ml.features.dates import date_order, parse_dates

ONEHOT_MAX_UNIQUE = 20
_NONNUM = re.compile(r"[,\s$€£%]")


@dataclass
class FeatureConfig:
    numeric: list[str] = field(default_factory=list)
    numeric_text: list[str] = field(default_factory=list)  # numbers stored as text ("$5")
    dates: dict[str, str] = field(default_factory=dict)  # column -> day/month order
    onehot: list[str] = field(default_factory=list)
    target_encoded: list[str] = field(default_factory=list)  # high-cardinality categories
    excluded: dict[str, str] = field(default_factory=dict)  # column -> reason
    target_encoding_cv: int = 5

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "FeatureConfig":
        return cls(**data)

    @property
    def input_columns(self) -> list[str]:
        return [*self.numeric, *self.numeric_text, *self.dates, *self.onehot, *self.target_encoded]


class NumericText(BaseEstimator, TransformerMixin):
    """ "$1,234" / "12%" -> 1234.0 / 12.0; anything unparseable -> NaN."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return X.apply(
            lambda c: pd.to_numeric(
                c.astype("string").str.replace(_NONNUM, "", regex=True), errors="coerce"
            )  # fmt: skip
        ).to_numpy(dtype=float)

    def get_feature_names_out(self, names=None):
        return np.asarray(names)


class DateParts(BaseEstimator, TransformerMixin):
    """Each date column -> year, month, day of month, day of week, weekend flag."""

    def __init__(self, orders: dict[str, str] | None = None):
        self.orders = orders

    def fit(self, X, y=None):
        self.columns_ = list(pd.DataFrame(X).columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        parts = []
        for c in self.columns_:
            ts = parse_dates(X[c], (self.orders or {}).get(c))
            parts += [ts.dt.year, ts.dt.month, ts.dt.day, ts.dt.day_of_week,
                      (ts.dt.day_of_week >= 5).astype(float).where(ts.notna())]  # fmt: skip
        return np.column_stack([p.to_numpy(dtype=float) for p in parts])

    def get_feature_names_out(self, names=None):
        return np.asarray(
            [f"{c}_{p}" for c in self.columns_ for p in ("year", "month", "day", "dow", "weekend")]
        )


def plan_features(
    X: pd.DataFrame,
    excluded: dict[str, dict[str, str]] | None = None,
    *,
    keep_out: tuple[str, ...] = (),
) -> FeatureConfig:
    """Decide how each column is used. ``excluded`` is the quality report's
    ``excluded_columns``; ``keep_out`` are columns that must never be features (target,
    time or entity identifiers)."""
    cfg = FeatureConfig()
    for name, info in (excluded or {}).items():
        if name in X.columns:
            cfg.excluded[name] = info.get("reason", "excluded")
    for name in keep_out:
        if name in X.columns:
            cfg.excluded.setdefault(name, "used as target, time or identifier")
    for name in X.columns:
        s = X[name]
        if name in cfg.excluded:
            continue
        if s.notna().sum() == 0:
            cfg.excluded[name] = "empty"
        elif s.nunique(dropna=True) <= 1:
            cfg.excluded[name] = "constant"
        elif pd.api.types.is_bool_dtype(s):
            cfg.onehot.append(name)
        elif pd.api.types.is_numeric_dtype(s):
            cfg.numeric.append(name)
        elif (order := date_order(s)) is not None:
            cfg.dates[name] = order
        elif _mostly_numeric(s):
            cfg.numeric_text.append(name)
        elif s.nunique() <= ONEHOT_MAX_UNIQUE:
            cfg.onehot.append(name)
        else:
            cfg.target_encoded.append(name)
    if not cfg.input_columns:
        raise ValueError("no usable feature columns remain")
    return cfg


def _mostly_numeric(s: pd.Series, share: float = 0.9) -> bool:
    vals = s.dropna().astype("string")
    if vals.empty:
        return False
    ok = pd.to_numeric(vals.str.replace(_NONNUM, "", regex=True), errors="coerce").notna()
    return bool(ok.mean() >= share)


def build_preprocessor(cfg: FeatureConfig, task: str = "binary") -> ColumnTransformer:
    """Unfitted transformer. Numbers get a median fill plus a missing-value flag."""
    num = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)  # noqa: E731
    cat_fill = SimpleImputer(strategy="constant", fill_value="__missing__")
    steps = []
    if cfg.numeric:
        steps.append(("num", num(), cfg.numeric))
    if cfg.numeric_text:
        steps.append(
            ("numtext", Pipeline([("parse", NumericText()), ("fill", num())]), cfg.numeric_text)
        )  # noqa: E501
    if cfg.dates:
        steps.append(
            ("dates", Pipeline([("parts", DateParts(cfg.dates)), ("fill", num())]), list(cfg.dates))
        )  # noqa: E501
    if cfg.onehot:
        steps.append(("onehot", Pipeline([
            ("fill", cat_fill),
            ("enc", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                                  sparse_output=False)),
        ]), cfg.onehot))  # fmt: skip
    if cfg.target_encoded:
        te_type = "continuous" if task in ("regression", "forecast") else "auto"
        steps.append(("target", Pipeline([
            ("fill", cat_fill),
            ("enc", TargetEncoder(cv=cfg.target_encoding_cv, target_type=te_type)),
        ]), cfg.target_encoded))  # fmt: skip
    return ColumnTransformer(steps, remainder="drop", verbose_feature_names_out=False)
