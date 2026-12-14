"""Experiment tracking: one row per training attempt, one per candidate tried."""

import math
from dataclasses import asdict, is_dataclass
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from studio.storage.keys import check_id, validate_tenant_id


def _clean(obj: Any) -> Any:
    """JSON that Postgres accepts: no NaN/Infinity, numpy scalars unwrapped."""
    if is_dataclass(obj) and not isinstance(obj, type):
        obj = asdict(obj)
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


class ExperimentRepo:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=False, row_factory=dict_row)

    def save(
        self,
        *,
        tenant_id: str,
        job_id: int,
        attempt: int,
        model_id: str,
        dataset_id: str,
        output_key: str,
        outcome: Any,
        task_spec: dict[str, Any] | None = None,
        intent_id: str | None = None,
        comparison: dict[str, Any] | None = None,
    ) -> int:
        """Write the experiment and its candidates in one transaction. Saving the same
        (job, attempt) again replaces it, so a re-run is idempotent."""
        o = outcome
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM experiments WHERE job_id = %s AND attempt = %s AND tenant_id = %s",
                (job_id, attempt, validate_tenant_id(tenant_id)),
            )
            row = conn.execute(
                "INSERT INTO experiments (tenant_id, job_id, attempt, model_id, dataset_id, "
                "output_key, task, primary_metric, seed, task_spec, intent_id, split, "
                "feature_config, selection, segments, test_metrics, baseline_test_metrics, "
                "gate, winner, gate_passed, comparison) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "RETURNING id",
                (
                    tenant_id, job_id, attempt, check_id(model_id), check_id(dataset_id),
                    output_key, o.task, o.primary_metric, o.seed,
                    Jsonb(_clean(task_spec)) if task_spec else None, intent_id,
                    Jsonb(_clean(o.split)), Jsonb(_clean(o.feature_config)),
                    Jsonb(_clean(o.selection)), Jsonb(_clean(o.segments)),
                    Jsonb(_clean(o.test_metrics)), Jsonb(_clean(o.baseline_test_metrics)),
                    Jsonb(_clean(o.gate)), o.winner, bool(o.gate["passed"]),
                    Jsonb(_clean(comparison)) if comparison else None,
                ),
            ).fetchone()  # fmt: skip
            for c in o.candidates:
                conn.execute(
                    "INSERT INTO experiment_candidates (experiment_id, algorithm, label, status, "
                    "note, params, cv_score, cv_std, train_score, gap, adjusted, fit_seconds, "
                    "peak_rss_mb, searched, rank, selected) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (
                        row["id"], c.id, c.label, c.status, c.note, Jsonb(_clean(c.params)),
                        _clean(c.cv_score), _clean(c.cv_std), _clean(c.train_score),
                        _clean(c.gap), _clean(c.adjusted), c.fit_seconds, c.peak_rss_mb,
                        c.searched, c.rank, c.selected,
                    ),
                )  # fmt: skip
            return row["id"]

    def get_for_model(
        self, tenant_id: str, model_id: str, output_key: str
    ) -> dict[str, Any] | None:
        """The experiment of the attempt that produced ``output_key``, with its candidates."""
        with self._connect() as conn:
            exp = conn.execute(
                "SELECT * FROM experiments WHERE tenant_id = %s AND model_id = %s "
                "AND output_key = %s",
                (validate_tenant_id(tenant_id), check_id(model_id), output_key),
            ).fetchone()
            if exp is None:
                return None
            cands = conn.execute(
                "SELECT algorithm, label, status, note, params, cv_score, cv_std, train_score, "
                "gap, adjusted, fit_seconds, peak_rss_mb, searched, rank, selected "
                "FROM experiment_candidates WHERE experiment_id = %s ORDER BY "
                "selected DESC, rank NULLS LAST, id",
                (exp["id"],),
            ).fetchall()
        exp["created_at"] = exp["created_at"].isoformat()
        exp["candidates"] = cands
        return exp

    def task_spec(self, tenant_id: str, model_id: str) -> dict[str, Any] | None:
        """The task spec a model was trained with (what a retrain starts from)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT task_spec FROM experiments WHERE tenant_id = %s AND model_id = %s "
                "ORDER BY id DESC LIMIT 1",
                (validate_tenant_id(tenant_id), check_id(model_id)),
            ).fetchone()
        return row["task_spec"] if row else None
