"""jobs and job_runs

Revision ID: 0001
Revises:
"""

from alembic import op

revision = "0001"
down_revision = None

UP = [
    """
    CREATE TABLE jobs (
        id               BIGSERIAL PRIMARY KEY,
        task_name        TEXT NOT NULL,
        payload          JSONB NOT NULL DEFAULT '{}',
        status           TEXT NOT NULL DEFAULT 'todo'
            CHECK (status IN ('todo', 'doing', 'done', 'failed', 'cancelled')),
        attempts         INT NOT NULL DEFAULT 0,
        max_attempts     INT NOT NULL DEFAULT 3,
        worker_id        TEXT,
        heartbeat        TIMESTAMPTZ,
        cancel_requested BOOLEAN NOT NULL DEFAULT false,
        error            TEXT,
        output_key       TEXT,
        created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
        finished_at      TIMESTAMPTZ
    )
    """,
    "CREATE INDEX jobs_todo_idx ON jobs (id) WHERE status = 'todo'",
    "CREATE INDEX jobs_doing_heartbeat_idx ON jobs (heartbeat) WHERE status = 'doing'",
    "CREATE INDEX jobs_model_idx ON jobs ((payload->>'model_id')) WHERE task_name = 'train'",
    """
    CREATE TABLE job_runs (
        id          BIGSERIAL PRIMARY KEY,
        job_id      BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
        attempt     INT NOT NULL,
        worker_id   TEXT,
        status      TEXT NOT NULL DEFAULT 'running'
            CHECK (status IN ('running', 'done', 'failed', 'stalled', 'cancelled', 'discarded')),
        progress    INT NOT NULL DEFAULT 0,
        message     TEXT,
        output_key  TEXT,
        error       TEXT,
        started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        finished_at TIMESTAMPTZ,
        UNIQUE (job_id, attempt)
    )
    """,
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP TABLE job_runs")
    op.execute("DROP TABLE jobs")
