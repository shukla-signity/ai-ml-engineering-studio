"""experiments and experiment_candidates (Phase 5C)

Revision ID: 0005
Revises: 0004

One experiment per training attempt: what was asked (the task spec), how the data was split,
every candidate that was tried and how it scored, which one won and why, the test-set result
and the promotion gate. ``output_key`` ties the row to the storage prefix of the attempt that
produced the model, so a late or retried attempt can never be mistaken for the real one.
"""

from alembic import op

revision = "0005"
down_revision = "0004"

UP = [
    """
    CREATE TABLE experiments (
        id            BIGSERIAL PRIMARY KEY,
        tenant_id     TEXT NOT NULL REFERENCES tenants (id),
        job_id        BIGINT NOT NULL,
        attempt       INTEGER NOT NULL,
        model_id      TEXT NOT NULL,
        dataset_id    TEXT NOT NULL,
        output_key    TEXT NOT NULL,
        task          TEXT NOT NULL,
        primary_metric TEXT NOT NULL,
        seed          INTEGER NOT NULL,
        task_spec     JSONB,
        intent_id     TEXT,
        split         JSONB NOT NULL,
        feature_config JSONB NOT NULL,
        selection     JSONB NOT NULL,
        segments      JSONB NOT NULL,
        test_metrics  JSONB NOT NULL,
        baseline_test_metrics JSONB NOT NULL,
        gate          JSONB NOT NULL,
        winner        TEXT NOT NULL,
        gate_passed   BOOLEAN NOT NULL,
        created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (job_id, attempt)
    )
    """,
    "CREATE INDEX experiments_tenant_model_idx ON experiments (tenant_id, model_id)",
    """
    CREATE TABLE experiment_candidates (
        id            BIGSERIAL PRIMARY KEY,
        experiment_id BIGINT NOT NULL REFERENCES experiments (id) ON DELETE CASCADE,
        algorithm     TEXT NOT NULL,
        label         TEXT NOT NULL,
        status        TEXT NOT NULL,
        note          TEXT NOT NULL DEFAULT '',
        params        JSONB NOT NULL,
        cv_score      DOUBLE PRECISION,
        cv_std        DOUBLE PRECISION,
        train_score   DOUBLE PRECISION,
        gap           DOUBLE PRECISION,
        adjusted      DOUBLE PRECISION,
        fit_seconds   DOUBLE PRECISION,
        peak_rss_mb   DOUBLE PRECISION,
        searched      TEXT NOT NULL DEFAULT '',
        rank          INTEGER,
        selected      BOOLEAN NOT NULL DEFAULT false
    )
    """,
    "CREATE INDEX experiment_candidates_exp_idx ON experiment_candidates (experiment_id)",
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP TABLE experiment_candidates")
    op.execute("DROP TABLE experiments")
