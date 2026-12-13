"""Entity (customer) features from a transaction table, computed only from the past."""

import pandas as pd

from studio.ml.features.dates import parse_dates


def rfm_features(
    df: pd.DataFrame,
    entity_column: str,
    time_column: str,
    cutoff: pd.Timestamp,
    amount_column: str | None = None,
    product_column: str | None = None,
) -> pd.DataFrame:
    """One row per entity that has activity on or before ``cutoff``: recency, frequency,
    monetary, average order value, tenure and distinct products. Rows after the cutoff are
    ignored entirely, so no feature can see the period the label describes."""
    ts = parse_dates(df[time_column])
    data = df.assign(_ts=ts)
    data = data[data["_ts"].notna() & (data["_ts"] <= cutoff) & data[entity_column].notna()]
    g = data.groupby(entity_column)
    out = pd.DataFrame(
        {
            "recency_days": (cutoff - g["_ts"].max()).dt.total_seconds() / 86400,
            "frequency": g["_ts"].size(),
            "tenure_days": (cutoff - g["_ts"].min()).dt.total_seconds() / 86400,
        }
    )
    if amount_column:
        amt = pd.to_numeric(data[amount_column], errors="coerce")
        total = amt.groupby(data[entity_column]).sum()
        out["monetary"] = total
        out["avg_order_value"] = total / out["frequency"]
    if product_column:
        out["n_products"] = g[product_column].nunique()
    return out
