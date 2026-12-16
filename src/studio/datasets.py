"""Datasets: strict CSV ingestion, Parquet conversion, profiling, and DB records.

Ingestion is deliberately strict. Everything that would otherwise surface later as a
confusing training failure (duplicate headers, non-UTF-8 bytes, ragged rows, +/-inf)
is either rejected here with a message a user can act on, or repaired and reported
as a warning in the profile.
"""

import csv
import io
import math
import os
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
import polars as pl
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from studio.storage.keys import check_id, validate_tenant_id
from studio.storage.objects import ObjectStore

MAX_COLUMNS = 500
MAX_NAME_CHARS = 128
NULL_VALUES = ["", "NA", "N/A", "NaN", "nan", "null", "NULL", "None"]


class DatasetError(ValueError):
    """The file can't be used as a dataset. The message is safe to show to the user."""


@dataclass
class Ingested:
    parquet: bytes
    profile: dict[str, Any]
    frame: pl.DataFrame


# ---- ingestion --------------------------------------------------------------


def _read_header(data: bytes) -> list[str]:
    try:
        reader = csv.reader(io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline=""))
        row = next(reader, None)
    except UnicodeDecodeError as exc:
        raise DatasetError("file is not valid UTF-8 text; re-save it as UTF-8 CSV") from exc
    except csv.Error as exc:
        raise DatasetError(f"could not read the header row: {exc}") from exc
    if not row:
        raise DatasetError("CSV is empty")
    return row


def _check_names(header: list[str]) -> list[str]:
    names = [h.strip() for h in header]
    if len(names) > MAX_COLUMNS:
        raise DatasetError(f"too many columns ({len(names)}); the limit is {MAX_COLUMNS}")
    seen: set[str] = set()
    for i, name in enumerate(names, start=1):
        if not name:
            raise DatasetError(f"column {i} has an empty name")
        if len(name) > MAX_NAME_CHARS or not name.isprintable():
            raise DatasetError(f"column {i} has an unusable name")
        if name in seen:
            raise DatasetError(f"duplicate column name: '{name}'")
        seen.add(name)
    return names


def kind_of(dtype: pl.DataType) -> str:
    if dtype.is_integer():
        return "integer"
    if dtype.is_float():
        return "float"
    if dtype == pl.Boolean:
        return "boolean"
    if dtype == pl.String:
        return "string"
    if dtype.is_temporal():
        return "datetime"
    return "other"


def _finite(x: Any) -> Any:
    return x if x is None or not isinstance(x, float) or math.isfinite(x) else None


def parse_csv(data: bytes) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Parse and clean. Returns (frame, warnings)."""
    names = _check_names(_read_header(data))
    try:
        df = pl.read_csv(
            io.BytesIO(data),
            null_values=NULL_VALUES,
            infer_schema_length=None,  # scan every row so a late stray string can't slip by
            try_parse_dates=False,  # dates stay text until feature engineering (Phase 5)
        )
    except pl.exceptions.NoDataError as exc:
        raise DatasetError("CSV is empty") from exc
    except Exception as exc:
        msg = str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__
        if "utf-8" in msg.lower():
            msg = "file is not valid UTF-8 text; re-save it as UTF-8 CSV"
        raise DatasetError(f"could not parse CSV: {msg}") from exc

    if len(df.columns) != len(names):
        raise DatasetError("header and data have a different number of columns")
    df.columns = names
    if df.height == 0:
        raise DatasetError("CSV has a header but no data rows")

    warnings: list[dict[str, Any]] = []
    for name in df.columns:
        dtype = df.schema[name]
        if dtype == pl.Null:
            df = df.with_columns(pl.col(name).cast(pl.String))
        elif kind_of(dtype) == "other":
            raise DatasetError(f"column '{name}' has an unsupported type ({dtype})")
        elif dtype.is_float():
            s = df[name]
            bad = int((s.is_nan() | s.is_infinite()).sum() or 0)
            if bad:
                # sklearn rejects NaN/inf. Missing becomes null (imputed later); say so.
                df = df.with_columns(
                    pl.when(pl.col(name).is_nan() | pl.col(name).is_infinite())
                    .then(None)
                    .otherwise(pl.col(name))
                    .alias(name)
                )
                warnings.append(
                    {
                        "column": name,
                        "code": "non_finite_replaced",
                        "message": f"{bad} NaN/infinite value(s) were treated as missing",
                    }
                )
    return df, warnings


def profile_frame(df: pl.DataFrame, warnings: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    warnings = list(warnings or [])
    n = df.height
    columns = []
    for name in df.columns:
        s = df[name]
        kind = kind_of(s.dtype)
        nulls = s.null_count()
        n_unique = s.drop_nulls().n_unique()
        col: dict[str, Any] = {
            "name": name,
            "dtype": kind,
            "storage_type": str(s.dtype),
            "nulls": nulls,
            "null_pct": round(100 * nulls / n, 2),
            "n_unique": n_unique,
        }
        if kind in ("integer", "float") and nulls < n:
            col.update(min=_finite(s.min()), max=_finite(s.max()), mean=_finite(float(s.mean())))
        columns.append(col)

        if nulls == n:
            warnings.append({"column": name, "code": "all_null", "message": "column is empty"})
        else:
            if n_unique <= 1:
                warnings.append(
                    {"column": name, "code": "constant", "message": "column has a single value"}
                )
            if nulls / n > 0.5:
                warnings.append(
                    {
                        "column": name,
                        "code": "mostly_missing",
                        "message": f"{col['null_pct']}% of values are missing",
                    }
                )
            if kind == "string" and n >= 20 and n_unique / (n - nulls) > 0.9:
                warnings.append(
                    {
                        "column": name,
                        "code": "looks_like_id",
                        "message": "almost every value is different; probably an identifier, "
                        "not a useful feature",
                    }
                )
    return {"rows": n, "columns": columns, "warnings": warnings}


def ingest_csv(data: bytes) -> Ingested:
    df, warnings = parse_csv(data)
    profile = profile_frame(df, warnings)
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd")
    return Ingested(parquet=buf.getvalue(), profile=profile, frame=df)


def safe_name(filename: str | None) -> str:
    base = os.path.basename((filename or "").replace("\\", "/"))
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).lstrip(".").strip()[:100]
    return base or "dataset.csv"


def read_dataset_frame(store: ObjectStore, object_key: str) -> pl.DataFrame:
    """Load a stored dataset (hash-verified) as a Polars frame."""
    return pl.read_parquet(io.BytesIO(store.get(object_key)))


def read_dataset(store: ObjectStore, object_key: str) -> pd.DataFrame:
    """Load a stored dataset (hash-verified) as a pandas frame for scikit-learn."""
    return read_dataset_frame(store, object_key).to_pandas()


# ---- database ---------------------------------------------------------------


class DatasetRepo:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    def create(
        self,
        *,
        tenant_id: str,
        dataset_id: str,
        name: str,
        row_count: int,
        profile: dict[str, Any],
        object_key: str,
        parent_id: str | None = None,
        version: int = 1,
        append_info: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO datasets (id, tenant_id, name, row_count, profile, object_key, "
                "parent_id, version, append_info) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    check_id(dataset_id),
                    validate_tenant_id(tenant_id),
                    name,
                    row_count,
                    Jsonb(profile),
                    object_key,
                    check_id(parent_id) if parent_id else None,
                    version,
                    Jsonb(append_info) if append_info else None,
                ),
            )

    def get(self, tenant_id: str, dataset_id: str) -> dict[str, Any] | None:
        """Tenant-scoped: another tenant's dataset id behaves exactly like a missing one."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT d.id, d.tenant_id, d.name, d.row_count, d.profile, d.object_key, "
                "d.created_at, d.parent_id, d.version, d.append_info, o.sha256 "
                "FROM datasets d JOIN objects o ON o.key = d.object_key "
                "WHERE d.tenant_id = %s AND d.id = %s",
                (validate_tenant_id(tenant_id), check_id(dataset_id)),
            ).fetchone()

    def recent(self, tenant_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """The tenant's datasets, newest first. Summaries only: no profile columns."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT d.id, d.name, d.row_count, d.version, d.parent_id, d.created_at, "
                "jsonb_array_length(d.profile->'columns') AS n_columns, "
                "NOT EXISTS (SELECT 1 FROM datasets c WHERE c.tenant_id = d.tenant_id "
                "AND c.parent_id = d.id) AS is_newest "
                "FROM datasets d WHERE d.tenant_id = %s ORDER BY d.created_at DESC, d.id "
                "LIMIT %s",
                (validate_tenant_id(tenant_id), max(1, min(limit, 500))),
            ).fetchall()

    def lineage(self, tenant_id: str, dataset_id: str) -> list[dict[str, Any]]:
        """The dataset and everything it grew from, newest first (each row: id, version,
        parent_id, row_count, created_at). Tenant-scoped like get()."""
        with self._connect() as conn:
            return conn.execute(
                "WITH RECURSIVE chain AS ("
                " SELECT id, tenant_id, parent_id, version, row_count, created_at, 1 AS depth "
                " FROM datasets WHERE tenant_id = %s AND id = %s"
                " UNION ALL"
                " SELECT d.id, d.tenant_id, d.parent_id, d.version, d.row_count, d.created_at,"
                " c.depth + 1 FROM datasets d JOIN chain c ON d.id = c.parent_id"
                " AND d.tenant_id = c.tenant_id) "
                "SELECT id, parent_id, version, row_count, created_at FROM chain ORDER BY depth",
                (validate_tenant_id(tenant_id), check_id(dataset_id)),
            ).fetchall()

    def newest_descendant(self, tenant_id: str, dataset_id: str) -> str:
        """The most recently created dataset that grew from ``dataset_id`` (itself if none)."""
        with self._connect() as conn:
            row = conn.execute(
                "WITH RECURSIVE tree AS ("
                " SELECT id, tenant_id, created_at FROM datasets WHERE tenant_id = %s AND id = %s"
                " UNION ALL"
                " SELECT d.id, d.tenant_id, d.created_at FROM datasets d JOIN tree t"
                " ON d.parent_id = t.id AND d.tenant_id = t.tenant_id) "
                "SELECT id FROM tree ORDER BY created_at DESC, id DESC LIMIT 1",
                (validate_tenant_id(tenant_id), check_id(dataset_id)),
            ).fetchone()
        return row["id"] if row else dataset_id

    # ---- quality reports ----------------------------------------------------
    # One row per (dataset, target, task); target and task are '' for the dataset-only
    # report. Re-analysing replaces the row: the dataset never changes, so the same
    # inputs give the same report (this also makes a retried job harmless).

    def save_report(
        self,
        tenant_id: str,
        dataset_id: str,
        target: str | None,
        task: str | None,
        report: dict[str, Any],
        job_id: int | None = None,
    ) -> None:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO dataset_reports (dataset_id, tenant_id, target, task, report, job_id) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (dataset_id, target, task) DO UPDATE "
                "SET report = EXCLUDED.report, job_id = EXCLUDED.job_id, created_at = now() "
                "WHERE dataset_reports.tenant_id = EXCLUDED.tenant_id",
                (
                    check_id(dataset_id),
                    validate_tenant_id(tenant_id),
                    target or "",
                    task or "",
                    Jsonb(report),
                    job_id,
                ),
            )
            if cur.rowcount != 1:
                # The row exists but belongs to another tenant. Never overwrite it.
                raise PermissionError("that dataset's report belongs to another tenant")

    def get_report(
        self, tenant_id: str, dataset_id: str, target: str | None, task: str | None
    ) -> dict[str, Any] | None:
        """Tenant-scoped, like get(): another tenant's report behaves like a missing one."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report FROM dataset_reports "
                "WHERE tenant_id = %s AND dataset_id = %s AND target = %s AND task = %s",
                (validate_tenant_id(tenant_id), check_id(dataset_id), target or "", task or ""),
            ).fetchone()
            return row["report"] if row else None
