"""Appending rows to a dataset: the new file must have the same columns and types, rows that
are already there are dropped (and counted), and what is left becomes a new dataset version.

Nothing here touches storage or the database; it works on two Polars frames and says what it
did, so the API can show the overlap before anyone retrains on it.
"""

from dataclasses import dataclass
from typing import Any

import polars as pl

from studio.datasets import kind_of

_NULL = "\x00NULL"
_SEP = "\x1f"
_KEY = "__row_key"


class AppendRejected(ValueError):
    """The file cannot be appended. ``code`` and ``details`` are safe to show to the user."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass
class Appended:
    frame: pl.DataFrame
    report: dict[str, Any]


def _all_null(s: pl.Series) -> bool:
    return s.null_count() == len(s)


def _target_dtype(old: pl.Series, new: pl.Series) -> pl.DataType | None:
    """The type a column has once both frames are combined, or None when they don't fit.
    Integers and floats mix (the result is float); an empty column fits any type."""
    if _all_null(new):
        return old.dtype if not _all_null(old) else new.dtype
    if _all_null(old):
        return new.dtype
    a, b = kind_of(old.dtype), kind_of(new.dtype)
    if a == b:
        return old.dtype if old.dtype == new.dtype else pl.Float64 if a == "float" else old.dtype
    if {a, b} == {"integer", "float"}:
        return pl.Float64
    return None


def schema_differences(old: pl.DataFrame, new: pl.DataFrame) -> list[dict[str, Any]]:
    """Everything that stops ``new`` from being appended to ``old``, in plain language."""
    diffs: list[dict[str, Any]] = []
    for name in old.columns:
        if name not in new.columns:
            diffs.append({"column": name, "code": "missing_column",
                          "message": f"the file has no column '{name}'"})  # fmt: skip
    for name in new.columns:
        if name not in old.columns:
            diffs.append({"column": name, "code": "extra_column",
                          "message": f"'{name}' is not a column of the dataset"})  # fmt: skip
    for name in old.columns:
        if name in new.columns and _target_dtype(old[name], new[name]) is None:
            diffs.append({
                "column": name, "code": "type_mismatch",
                "message": f"'{name}' is {kind_of(old[name].dtype)} in the dataset but "
                f"{kind_of(new[name].dtype)} in the file",
            })  # fmt: skip
    return diffs


def _row_keys(df: pl.DataFrame) -> pl.Series:
    """One exact string per row (values and nulls), so equal rows have equal keys."""
    cols = [pl.col(c).cast(pl.String).fill_null(_NULL) for c in df.columns]
    return df.select(pl.concat_str(cols, separator=_SEP).alias(_KEY))[_KEY]


def combine(old: pl.DataFrame, new: pl.DataFrame, key_column: str | None = None) -> Appended:
    """Append ``new`` to ``old``. Rows of ``new`` that already exist are dropped:

    * an *exact duplicate* has every value equal to a row of ``old``;
    * with ``key_column``, a row whose key already exists in ``old`` is a *key conflict* and is
      dropped too (the stored row wins), whether or not its other values differ.
    """
    if key_column is not None and key_column not in old.columns:
        raise AppendRejected(
            "unknown_key_column", f"key column '{key_column}' is not in the dataset"
        )
    diffs = schema_differences(old, new)
    if diffs:
        raise AppendRejected(
            "schema_mismatch",
            "the file's columns do not match the dataset: "
            + "; ".join(d["message"] for d in diffs),
            {"differences": diffs},
        )
    target = {c: _target_dtype(old[c], new[c]) for c in old.columns}
    old = old.with_columns([pl.col(c).cast(t) for c, t in target.items()])
    new = new.select(old.columns).with_columns([pl.col(c).cast(t) for c, t in target.items()])

    old_keys, new_keys = _row_keys(old), _row_keys(new)
    exact = new_keys.is_in(old_keys.implode())
    key_hit = pl.Series([False] * new.height)
    if key_column is not None:
        present = new[key_column].is_not_null()
        key_hit = (new[key_column].is_in(old[key_column].drop_nulls().implode()) & present) & ~exact
    keep = ~(exact | key_hit)
    added = new.filter(keep)
    report: dict[str, Any] = {
        "rows_in_file": new.height,
        "rows_added": added.height,
        "exact_duplicates": int(exact.sum()),
        "key_column": key_column,
        "key_conflicts": int(key_hit.sum()),
        "duplicates_within_file": int(new_keys.filter(keep).is_duplicated().sum()),
        "overlap_pct": round(100 * (new.height - added.height) / new.height, 2),
        "rows_before": old.height,
        "rows_after": old.height + added.height,
    }
    if added.height == 0:
        raise AppendRejected(
            "nothing_to_append",
            "every row in the file is already in the dataset; there is nothing new to add",
            {"overlap": report},
        )
    return Appended(pl.concat([old, added], how="vertical"), report)
