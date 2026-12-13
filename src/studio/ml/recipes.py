"""Label recipes: backend code that turns a confirmed definition into labels.

A recipe is chosen by id and given parameters (by the form, or proposed by an LLM and then
confirmed by the user). The LLM never writes the logic. Every recipe is a pure function of
the transaction table, and it fixes a *cutoff*: features may only use rows up to the cutoff,
labels only look at the window after it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from studio.ml.features.dates import parse_dates


class InactivityChurn(BaseModel):
    entity_column: str
    time_column: str
    window_days: int = Field(ge=1, le=730)


class FuturePurchaseOf(BaseModel):
    entity_column: str
    time_column: str
    product_column: str
    product: str
    window_days: int = Field(ge=1, le=730)


class AggregateForecast(BaseModel):
    time_column: str
    value_column: str
    freq: str = Field(pattern="^[DWM]$")
    horizon: int = Field(ge=1, le=366)


@dataclass
class Labelled:
    labels: pd.DataFrame  # entity column + "label"
    cutoff: pd.Timestamp  # features may use rows with time <= cutoff


@dataclass
class Recipe:
    id: str
    task: str
    params_model: type[BaseModel]
    describe: str
    apply: Callable[[pd.DataFrame, Any], Any]
    #: parameters that *define* the label (what counts as "stopped buying"). Whoever proposes
    #: the recipe must have them confirmed by the person before the label is trusted.
    definition_params: tuple[str, ...] = ()

    def parse(self, params: dict[str, Any]) -> Any:
        try:
            return self.params_model(**params)
        except ValidationError as exc:
            msgs = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            raise ValueError(f"recipe '{self.id}' parameters are invalid: {msgs}") from exc

    def columns(self, params: dict[str, Any]) -> list[str]:
        p = self.parse(params)
        return [getattr(p, f) for f in type(p).model_fields if f.endswith("_column")]

    def run(self, df: pd.DataFrame, params: dict[str, Any]) -> Any:
        return self.apply(df, self.parse(params))


def _split(df: pd.DataFrame, entity: str, time: str, window_days: int):
    ts = parse_dates(df[time])
    if ts.isna().all():
        raise ValueError(f"column '{time}' has no usable dates")
    end = ts.max()
    cutoff = end - pd.Timedelta(days=window_days)
    if ts.min() > cutoff:
        raise ValueError(f"the data spans less than the {window_days}-day window")
    data = df.assign(_ts=ts).dropna(subset=["_ts", entity])
    return data, data[data["_ts"] <= cutoff], data[data["_ts"] > cutoff], cutoff


def _inactivity_churn(df: pd.DataFrame, p: InactivityChurn) -> Labelled:
    """label 1 = an entity that bought before the cutoff and did NOT buy in the window."""
    _, before, after, cutoff = _split(df, p.entity_column, p.time_column, p.window_days)
    active_after = set(after[p.entity_column])
    ents = pd.Series(before[p.entity_column].unique(), name=p.entity_column)
    labels = ents.to_frame().assign(label=(~ents.isin(active_after)).astype(int))
    return Labelled(labels, cutoff)


def _future_purchase(df: pd.DataFrame, p: FuturePurchaseOf) -> Labelled:
    """label 1 = an entity that bought before the cutoff and buys `product` in the window."""
    _, before, after, cutoff = _split(df, p.entity_column, p.time_column, p.window_days)
    bought = set(after.loc[after[p.product_column].astype(str) == p.product, p.entity_column])
    ents = pd.Series(before[p.entity_column].unique(), name=p.entity_column)
    labels = ents.to_frame().assign(label=ents.isin(bought).astype(int))
    return Labelled(labels, cutoff)


def _aggregate_forecast(df: pd.DataFrame, p: AggregateForecast) -> pd.DataFrame:
    from studio.ml.features.forecast import resample_series

    return resample_series(df, p.time_column, p.value_column, p.freq)


RECIPES: dict[str, Recipe] = {
    r.id: r
    for r in [
        Recipe(
            "inactivity_churn",
            "binary",
            InactivityChurn,
            "customers who stop buying for N days",
            _inactivity_churn,
            definition_params=("window_days",),
        ),  # fmt: skip
        Recipe(
            "future_purchase_of",
            "binary",
            FuturePurchaseOf,
            "customers who will buy a given product within N days",
            _future_purchase,
            definition_params=("product", "window_days"),
        ),  # fmt: skip
        Recipe(
            "aggregate_forecast",
            "forecast",
            AggregateForecast,
            "total of a value per period, forecast ahead",
            _aggregate_forecast,
        ),  # fmt: skip
    ]
}


_TYPE_NAMES = {"integer": "integer", "string": "text", "number": "number"}


def catalog() -> list[dict[str, Any]]:
    """The recipes in a form an LLM prompt can list: id, task, what it does, its parameters."""
    out = []
    for r in RECIPES.values():
        props = r.params_model.model_json_schema()["properties"]
        params = {n: _TYPE_NAMES.get(p.get("type", ""), "text") for n, p in props.items()}
        out.append({"id": r.id, "task": r.task, "describe": r.describe, "params": params,
                    "user_defined": list(r.definition_params)})  # fmt: skip
    return out
