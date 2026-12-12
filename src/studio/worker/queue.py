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


class Queue:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    # ---- producers ------------------------------------------------------

    def enqueue(self, task_name: str, payload: dict[str, Any], max_attempts: int = 3) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "INSERT INTO jobs (task_name, payload, max_attempts) "
                "VALUES (%s, %s::jsonb, %s) RETURNING id",
                (task_name, json.dumps(payload), max_attempts),
            ).fetchone()
            return row["id"]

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
        """Atomically take the oldest queued job and open a run row for the attempt."""
        with self._connect() as conn, conn.transaction():
            job = conn.execute(
                """
                WITH picked AS (
                    SELECT id FROM jobs WHERE status = 'todo'
                    ORDER BY id LIMIT 1
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE jobs j SET
                    status = 'doing', worker_id = %s, heartbeat = now(),
                    attempts = j.attempts + 1, updated_at = now()
                FROM picked WHERE j.id = picked.id
                RETURNING j.id, j.task_name, j.payload, j.attempts, j.max_attempts
                """,
                (worker_id,),
            ).fetchone()
            if job:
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

    def find_train_job(self, model_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute(
                self._JOB_SELECT + " WHERE j.task_name = 'train' AND j.payload->>'model_id' = %s",
                (model_id,),
            ).fetchone()

    def list_runs(self, job_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM job_runs WHERE job_id = %s ORDER BY attempt", (job_id,)
            ).fetchall()
