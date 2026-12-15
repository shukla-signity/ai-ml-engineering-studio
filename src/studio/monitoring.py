"""Live monitoring storage: the prediction log, recorded actuals, monitor runs and alerts.

Every query is scoped by ``tenant_id``; an actual can only attach to a prediction of the same
tenant and model (a composite foreign key backs that up). Alerts are deduplicated: at most one
live (open or acknowledged) alert per model, kind and key, which the monitor refreshes in place
and resolves when the condition clears.
"""

import json
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from studio.storage.keys import check_id, validate_tenant_id

ALERT_COLUMNS = (
    "id, model_name, model_id, kind, key, severity, message, details, status, acknowledged_by, "
    "created_at, updated_at, resolved_at"
)


def _plain(v: Any) -> Any:
    """JSON-safe: NaN and numpy scalars become None / Python numbers."""
    if isinstance(v, float) and v != v:
        return None
    if hasattr(v, "item"):
        return _plain(v.item())
    return v


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    return {str(k): _plain(v) for k, v in d.items()}


class MonitoringRepo:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=False, row_factory=dict_row)

    # ---- the prediction log ---------------------------------------------------------

    def log(
        self,
        tenant_id: str,
        model_id: str,
        name: str | None,
        version: int | None,
        rows: list[tuple[dict[str, Any], dict[str, Any]]],
    ) -> list[int]:
        """Store (features, prediction) pairs; returns one id per row, in order."""
        tenant_id, model_id = validate_tenant_id(tenant_id), check_id(model_id)
        ids = []
        with self._connect() as conn, conn.transaction():
            for features, prediction in rows:
                ids.append(conn.execute(
                    "INSERT INTO prediction_log (tenant_id, model_id, model_name, version, "
                    "features, prediction) VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                    (tenant_id, model_id, name, version, Jsonb(_jsonable(features)),
                     Jsonb(_jsonable(prediction))),
                ).fetchone()["id"])  # fmt: skip
        return ids

    def record_actuals(
        self, tenant_id: str, model_id: str, items: list[tuple[int, Any]]
    ) -> tuple[int, list[int]]:
        """Attach outcomes to logged predictions of this tenant's model. Returns
        (how many were stored, ids that are not this model's logged predictions)."""
        tenant_id, model_id = validate_tenant_id(tenant_id), check_id(model_id)
        ids = [i for i, _ in items]
        with self._connect() as conn, conn.transaction():
            known = {
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM prediction_log WHERE tenant_id = %s AND model_id = %s "
                    "AND id = ANY(%s)",
                    (tenant_id, model_id, ids),
                ).fetchall()
            }
            for pid, actual in items:
                if pid in known:
                    conn.execute(
                        "INSERT INTO prediction_actuals (prediction_id, tenant_id, actual) "
                        "VALUES (%s, %s, %s) ON CONFLICT (prediction_id) DO UPDATE "
                        "SET actual = EXCLUDED.actual, recorded_at = now()",
                        (pid, tenant_id, Jsonb(_plain(actual))),
                    )
        return len(known), sorted(set(ids) - known)

    def window(
        self, tenant_id: str, model_id: str, days: float, limit: int
    ) -> list[dict[str, Any]]:
        """The newest logged predictions of one model within ``days``, with their actuals."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT p.id, p.features, p.prediction, a.actual, p.created_at "
                "FROM prediction_log p LEFT JOIN prediction_actuals a "
                "ON a.prediction_id = p.id AND a.tenant_id = p.tenant_id "
                "WHERE p.tenant_id = %s AND p.model_id = %s "
                "AND p.created_at > now() - make_interval(secs => %s) "
                "ORDER BY p.id DESC LIMIT %s",
                (validate_tenant_id(tenant_id), check_id(model_id), days * 86400, limit),
            ).fetchall()

    def counts(self, tenant_id: str, model_id: str) -> dict[str, int]:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT count(*) AS logged, count(a.prediction_id) AS actuals "
                "FROM prediction_log p LEFT JOIN prediction_actuals a "
                "ON a.prediction_id = p.id AND a.tenant_id = p.tenant_id "
                "WHERE p.tenant_id = %s AND p.model_id = %s",
                (validate_tenant_id(tenant_id), check_id(model_id)),
            ).fetchone()
        return {"logged": r["logged"], "actuals": r["actuals"]}

    def prune(self, retention_days: float) -> int:
        """Delete log rows (and, by cascade, their actuals) older than the retention period."""
        with self._connect() as conn, conn.transaction():
            return conn.execute(
                "DELETE FROM prediction_log WHERE created_at < now() - make_interval(secs => %s)",
                (retention_days * 86400,),
            ).rowcount

    # ---- runs ------------------------------------------------------------------------

    def save_run(
        self, tenant_id: str, name: str, model_id: str, version: int, job_id: int | None,
        result: dict[str, Any],
    ) -> int:  # fmt: skip
        rep = result["report"]
        with self._connect() as conn, conn.transaction():
            return conn.execute(
                "INSERT INTO monitoring_runs (tenant_id, model_name, model_id, version, job_id, "
                "status, drift, n_rows, n_actuals, report) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (validate_tenant_id(tenant_id), name, check_id(model_id), version, job_id,
                 result["status"], result["drift"], rep["n_rows"], rep["n_actuals"],
                 Jsonb(json.loads(json.dumps(rep, default=_plain)))),
            ).fetchone()["id"]  # fmt: skip

    def latest_run(self, tenant_id: str, name: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute(
                "SELECT id, model_name, model_id, version, status, drift, n_rows, n_actuals, "
                "report, ran_at FROM monitoring_runs WHERE tenant_id = %s AND model_name = %s "
                "ORDER BY id DESC LIMIT 1",
                (validate_tenant_id(tenant_id), name),
            ).fetchone()

    def drift_flag(self, tenant_id: str, name: str) -> bool | None:
        """Did the latest complete monitor run of the *current production* model see drift?
        None when there has been no such run (not monitored, or too little traffic)."""
        with self._connect() as conn:
            r = conn.execute(
                "SELECT r.drift FROM monitoring_runs r JOIN model_versions v "
                "ON v.tenant_id = r.tenant_id AND v.model_id = r.model_id "
                "AND v.status = 'production' "
                "WHERE r.tenant_id = %s AND r.model_name = %s AND r.status = 'ok' "
                "ORDER BY r.id DESC LIMIT 1",
                (validate_tenant_id(tenant_id), name),
            ).fetchone()
        return None if r is None else r["drift"]

    # ---- alerts ----------------------------------------------------------------------

    def sync_alerts(
        self, tenant_id: str, name: str, model_id: str, findings: list[dict[str, Any]]
    ) -> dict[str, int]:
        """Make the live alerts match what the latest complete run found: refresh the ones still
        true, create the new ones, resolve the ones that cleared."""
        tenant_id, model_id = validate_tenant_id(tenant_id), check_id(model_id)
        opened = refreshed = resolved = 0
        with self._connect() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                         (f"alerts:{tenant_id}:{model_id}",))  # fmt: skip
            live = {
                (r["kind"], r["key"]): r["id"]
                for r in conn.execute(
                    "SELECT id, kind, key FROM model_alerts WHERE tenant_id = %s AND model_id = %s "
                    "AND status IN ('open', 'acknowledged')",
                    (tenant_id, model_id),
                ).fetchall()
            }
            seen = set()
            for f in findings:
                k = (f["kind"], f["key"])
                seen.add(k)
                if k in live:
                    conn.execute(
                        "UPDATE model_alerts SET severity = %s, message = %s, details = %s, "
                        "updated_at = now() WHERE id = %s",
                        (f["severity"], f["message"],
                         Jsonb(json.loads(json.dumps(f["details"], default=_plain))), live[k]),
                    )  # fmt: skip
                    refreshed += 1
                else:
                    conn.execute(
                        "INSERT INTO model_alerts (tenant_id, model_name, model_id, kind, key, "
                        "severity, message, details) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                        (tenant_id, name, model_id, f["kind"], f["key"], f["severity"],
                         f["message"],
                         Jsonb(json.loads(json.dumps(f["details"], default=_plain)))),
                    )  # fmt: skip
                    opened += 1
            for k, alert_id in live.items():
                if k not in seen:
                    conn.execute(
                        "UPDATE model_alerts SET status = 'resolved', resolved_at = now(), "
                        "updated_at = now() WHERE id = %s",
                        (alert_id,),
                    )
                    resolved += 1
        return {"opened": opened, "refreshed": refreshed, "resolved": resolved}

    def alerts(
        self, tenant_id: str, name: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        sql = f"SELECT {ALERT_COLUMNS} FROM model_alerts WHERE tenant_id = %s"
        args: list[Any] = [validate_tenant_id(tenant_id)]
        if name is not None:
            sql += " AND model_name = %s"
            args.append(name)
        if status == "live":
            sql += " AND status IN ('open', 'acknowledged')"
        elif status is not None:
            sql += " AND status = %s"
            args.append(status)
        with self._connect() as conn:
            return conn.execute(sql + " ORDER BY id DESC LIMIT 500", args).fetchall()

    def acknowledge(self, tenant_id: str, name: str, alert_id: int, actor: str | None):
        """Mark an open alert as seen. None when this tenant has no such alert on that model."""
        with self._connect() as conn, conn.transaction():
            return conn.execute(
                f"UPDATE model_alerts SET status = 'acknowledged', acknowledged_by = %s, "
                f"updated_at = now() WHERE id = %s AND tenant_id = %s AND model_name = %s "
                f"AND status = 'open' RETURNING {ALERT_COLUMNS}",
                (actor, alert_id, validate_tenant_id(tenant_id), name),
            ).fetchone()

    def alert_exists(self, tenant_id: str, name: str, alert_id: int) -> bool:
        with self._connect() as conn:
            return (
                conn.execute(
                    "SELECT 1 FROM model_alerts "
                    "WHERE id = %s AND tenant_id = %s AND model_name = %s",
                    (alert_id, validate_tenant_id(tenant_id), name),
                ).fetchone()
                is not None
            )

    # ---- scheduling ------------------------------------------------------------------

    def due(self, window_days: float, min_new: int) -> list[tuple[str, str]]:
        """(tenant, model name) of production models with at least ``min_new`` predictions
        logged since their last monitor run (or within the window, if never monitored)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT v.tenant_id, v.model_name
                FROM model_versions v
                WHERE v.status = 'production'
                  AND (SELECT count(*) FROM prediction_log p
                       WHERE p.tenant_id = v.tenant_id AND p.model_id = v.model_id
                         AND p.created_at > COALESCE(
                             (SELECT max(r.ran_at) FROM monitoring_runs r
                              WHERE r.tenant_id = v.tenant_id AND r.model_id = v.model_id),
                             now() - make_interval(secs => %s))) >= %s
                """,
                (window_days * 86400, min_new),
            ).fetchall()
        return [(r["tenant_id"], r["model_name"]) for r in rows]

    def enqueue_monitor(self, queue, tenant_id: str, name: str) -> int | None:
        """Queue a monitor job unless one for this model is already waiting or running.
        Returns the job id, or None when one is active."""
        tenant_id = validate_tenant_id(tenant_id)
        with self._connect() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                         (f"monitor:{tenant_id}:{name}",))  # fmt: skip
            active = conn.execute(
                "SELECT 1 FROM jobs WHERE tenant_id = %s AND task_name = 'monitor' "
                "AND payload->>'model_name' = %s AND status IN ('todo', 'doing')",
                (tenant_id, name),
            ).fetchone()
            if active:
                return None
            return queue.enqueue("monitor", {"model_name": name}, max_attempts=2,
                                 tenant_id=tenant_id)  # fmt: skip


def schedule_monitoring(repo: MonitoringRepo, queue, settings) -> list[tuple[str, str]]:
    """What the worker does every ``monitor_interval_s``: drop old log rows, then queue a monitor
    job for each production model that has seen enough new predictions. Returns what it queued."""
    repo.prune(settings.prediction_log_retention_days)
    queued = []
    for tenant, name in repo.due(settings.monitor_window_days, settings.monitor_min_rows):
        if repo.enqueue_monitor(queue, tenant, name) is not None:
            queued.append((tenant, name))
    return queued
