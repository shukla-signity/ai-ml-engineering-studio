"""Postgres job queue built on SELECT ... FOR UPDATE SKIP LOCKED.

Design (validated in spikes/procrastinate, see docs/architecture-spikes-report.md):

* A claim is one short transaction; no transaction stays open while a job runs.
* Delivery is at-least-once. An attempt can be abandoned (worker killed) and
  retried, so completion is compare-and-set on (job id, attempt number).
* A worker that dies stops heart-beating; `requeue_stalled` puts its job back.
* Every function opens its own short autocommit connection, so nothing sits
  "idle in transaction".
"""

import json
from typing import Any

import psycopg
from psycopg.rows import dict_row

TERMINAL = ("done", "failed", "cancelled")
DEFAULT_TENANT = "default"
CLAIM_RETRIES = 5


class _LostRace(Exception):
    """Another worker took a limited tenant's last slot between our pick and our lock."""


class Queue:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    # ---- producers ------------------------------------------------------

    def enqueue(
        self,
        task_name: str,
        payload: dict[str, Any],
        max_attempts: int = 3,
        tenant_id: str | None = None,
    ) -> int:
        """Queue a job owned by ``tenant_id`` (default: payload['tenant_id'], else the
        'default' tenant). The tenant must exist."""
        tenant = tenant_id or payload.get("tenant_id") or DEFAULT_TENANT
        with self._connect() as conn:
            row = conn.execute(
                "INSERT INTO jobs (task_name, payload, max_attempts, tenant_id) "
                "VALUES (%s, %s::jsonb, %s, %s) RETURNING id",
                (task_name, json.dumps(payload), max_attempts, tenant),
            ).fetchone()
            return row["id"]

    def active_count(self, tenant_id: str, *, exclude_task: str | None = None) -> int:
        """Queued + running jobs of one tenant (for the max_queued_jobs limit), optionally
        not counting one kind of job."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT count(*) AS n FROM jobs "
                "WHERE tenant_id = %s AND status IN ('todo', 'doing') "
                "AND (%s::text IS NULL OR task_name <> %s::text)",
                (tenant_id, exclude_task, exclude_task),
            ).fetchone()["n"]

    def request_cancel(self, job_id: int) -> str | None:
        """Cancel a queued job now, or flag a running one. None if already finished."""
        with self._connect() as conn:
            row = conn.execute(
                """
                UPDATE jobs SET
                    cancel_requested = true,
                    status = CASE WHEN status = 'todo' THEN 'cancelled' ELSE status END,
                    finished_at = CASE WHEN status = 'todo' THEN now() ELSE finished_at END,
                    updated_at = now()
                WHERE id = %s AND status IN ('todo', 'doing')
                RETURNING status
                """,
                (job_id,),
            ).fetchone()
            return row["status"] if row else None

    # ---- workers --------------------------------------------------------

    def claim(self, worker_id: str) -> dict[str, Any] | None:
        """Atomically take the oldest queued job whose tenant is below its concurrency
        limit, and open a run row for the attempt.

        Fairness: a tenant at its ``max_concurrent_jobs`` is skipped, so its backlog
        cannot occupy every worker while other tenants wait. The limit is enforced
        exactly: before claiming a limited tenant's job we lock that tenant's row
        (``FOR NO KEY UPDATE``, which doesn't block inserts that reference it) and
        recount, so two workers can't both take the last slot. If we lost that race we
        roll back and look again.
        """
        for _ in range(CLAIM_RETRIES):
            with self._connect() as conn:
                try:
                    with conn.transaction():
                        return self._try_claim(conn, worker_id)
                except _LostRace:
                    continue  # the transaction was rolled back; look again
        return None

    def _try_claim(self, conn: psycopg.Connection, worker_id: str):
        cand = conn.execute(
            """
            SELECT j.id, j.tenant_id, t.max_concurrent_jobs AS lim
            FROM jobs j JOIN tenants t ON t.id = j.tenant_id
            WHERE j.status = 'todo' AND t.suspended_at IS NULL
              AND (t.max_concurrent_jobs IS NULL
                   OR (SELECT count(*) FROM jobs d
                       WHERE d.tenant_id = j.tenant_id AND d.status = 'doing')
                      < t.max_concurrent_jobs)
            ORDER BY j.id LIMIT 1
            FOR UPDATE OF j SKIP LOCKED
            """
        ).fetchone()
        if cand is None:
            return None
        if cand["lim"] is not None:
            conn.execute(
                "SELECT 1 FROM tenants WHERE id = %s FOR NO KEY UPDATE", (cand["tenant_id"],)
            )
            running = conn.execute(
                "SELECT count(*) AS n FROM jobs WHERE tenant_id = %s AND status = 'doing'",
                (cand["tenant_id"],),
            ).fetchone()["n"]
            if running >= cand["lim"]:
                raise _LostRace  # claim() rolls back and tries again
        job = conn.execute(
            """
            UPDATE jobs SET
                status = 'doing', worker_id = %s, heartbeat = now(),
                attempts = attempts + 1, updated_at = now()
            WHERE id = %s
            RETURNING id, task_name, payload, attempts, max_attempts, tenant_id
            """,
            (worker_id, cand["id"]),
        ).fetchone()
        conn.execute(
            "INSERT INTO job_runs (job_id, attempt, worker_id) VALUES (%s, %s, %s)",
            (job["id"], job["attempts"], worker_id),
        )
        return job

    def heartbeat(self, job_id: int, attempt: int, worker_id: str) -> bool | None:
        """Refresh the lease. Returns cancel_requested, or None if the lease was lost
        (the job was swept and may now belong to another worker)."""
        with self._connect() as conn:
            row = conn.execute(
                """
                UPDATE jobs SET heartbeat = now()
                WHERE id = %s AND attempts = %s AND worker_id = %s AND status = 'doing'
                RETURNING cancel_requested
                """,
                (job_id, attempt, worker_id),
            ).fetchone()
            return row["cancel_requested"] if row else None

    def set_progress(self, job_id: int, attempt: int, progress: int, message: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE job_runs SET progress = %s, message = %s "
                "WHERE job_id = %s AND attempt = %s AND status = 'running'",
                (progress, message, job_id, attempt),
            )

    def complete(self, job_id: int, attempt: int, output_key: str) -> bool:
        """Compare-and-set completion. True only if this attempt is still the current one."""
        with self._connect() as conn, conn.transaction():
            won = conn.execute(
                """
                UPDATE jobs SET status = 'done', output_key = %s, error = NULL,
                    finished_at = now(), updated_at = now()
                WHERE id = %s AND attempts = %s AND status = 'doing'
                RETURNING id
                """,
                (output_key, job_id, attempt),
            ).fetchone()
            conn.execute(
                """
                UPDATE job_runs SET status = %s, progress = CASE WHEN %s THEN 100 ELSE progress END,
                    output_key = %s, finished_at = now()
                WHERE job_id = %s AND attempt = %s
                """,
                ("done" if won else "discarded", bool(won), output_key, job_id, attempt),
            )
            return won is not None

    def fail(self, job_id: int, attempt: int, error: str, retryable: bool = True) -> str | None:
        """Record a failed attempt. Returns the new job status ('todo' = will retry),
        or None if this attempt is no longer current."""
        with self._connect() as conn, conn.transaction():
            row = conn.execute(
                """
                UPDATE jobs SET
                    status = CASE WHEN %s AND attempts < max_attempts THEN 'todo' ELSE 'failed' END,
                    worker_id = NULL, heartbeat = NULL, error = %s, updated_at = now(),
                    finished_at = CASE WHEN %s AND attempts < max_attempts
                                       THEN NULL ELSE now() END
                WHERE id = %s AND attempts = %s AND status = 'doing'
                RETURNING status
                """,
                (retryable, error, retryable, job_id, attempt),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE job_runs SET status = 'failed', error = %s, finished_at = now() "
                    "WHERE job_id = %s AND attempt = %s",
                    (error, job_id, attempt),
                )
            return row["status"] if row else None

    def mark_cancelled(self, job_id: int, attempt: int) -> bool:
        with self._connect() as conn, conn.transaction():
            row = conn.execute(
                """
                UPDATE jobs SET status = 'cancelled', worker_id = NULL, heartbeat = NULL,
                    finished_at = now(), updated_at = now()
                WHERE id = %s AND attempts = %s AND status = 'doing'
                RETURNING id
                """,
                (job_id, attempt),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE job_runs SET status = 'cancelled', finished_at = now() "
                    "WHERE job_id = %s AND attempt = %s",
                    (job_id, attempt),
                )
            return row is not None

    def requeue_stalled(self, stale_seconds: float) -> list[tuple[int, int]]:
        """The sweeper: give back jobs whose worker stopped heart-beating.

        Returns (job_id, attempt) pairs that were abandoned.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                WITH stalled AS (
                    UPDATE jobs SET
                        status = CASE WHEN cancel_requested THEN 'cancelled'
                                      WHEN attempts >= max_attempts THEN 'failed'
                                      ELSE 'todo' END,
                        error = 'worker stopped heart-beating during attempt ' || attempts,
                        worker_id = NULL, heartbeat = NULL, updated_at = now(),
                        finished_at = CASE WHEN cancel_requested OR attempts >= max_attempts
                                           THEN now() END
                    WHERE status = 'doing'
                      AND heartbeat < now() - make_interval(secs => %s)
                    RETURNING id, attempts
                )
                UPDATE job_runs r SET status = 'stalled', finished_at = now()
                FROM stalled s WHERE r.job_id = s.id AND r.attempt = s.attempts
                RETURNING r.job_id, r.attempt
                """,
                (stale_seconds,),
            ).fetchall()
            return [(r["job_id"], r["attempt"]) for r in rows]

    # ---- readers --------------------------------------------------------

    _JOB_SELECT = """
        SELECT j.*, r.progress, r.message
        FROM jobs j
        LEFT JOIN LATERAL (
            SELECT progress, message FROM job_runs
            WHERE job_id = j.id ORDER BY attempt DESC LIMIT 1
        ) r ON true
    """

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute(self._JOB_SELECT + " WHERE j.id = %s", (job_id,)).fetchone()

    def find_train_job(self, model_id: str, tenant_id: str) -> dict[str, Any] | None:
        """The training job of a model, only if it belongs to ``tenant_id``."""
        with self._connect() as conn:
            return conn.execute(
                self._JOB_SELECT + " WHERE j.task_name = 'train' AND j.payload->>'model_id' = %s"
                " AND j.tenant_id = %s",
                (model_id, tenant_id),
            ).fetchone()

    def find_latest_job(
        self, tenant_id: str, task_name: str, payload_subset: dict[str, Any]
    ) -> dict[str, Any] | None:
        """The newest job of this tenant and kind whose payload contains ``payload_subset``
        (JSON containment; a None value matches a JSON null)."""
        with self._connect() as conn:
            return conn.execute(
                self._JOB_SELECT + " WHERE j.tenant_id = %s AND j.task_name = %s"
                " AND j.payload @> %s::jsonb ORDER BY j.id DESC LIMIT 1",
                (tenant_id, task_name, json.dumps(payload_subset)),
            ).fetchone()

    def list_runs(self, job_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM job_runs WHERE job_id = %s ORDER BY attempt", (job_id,)
            ).fetchall()
