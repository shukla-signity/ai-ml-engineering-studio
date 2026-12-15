"""prediction log, actuals, monitoring runs and model alerts (Phase 5E)

Revision ID: 0009
Revises: 0008

* ``prediction_log``: what each served prediction was asked and answered (features and output),
  per tenant. Rows are pruned after a retention period by the monitor job.
* ``prediction_actuals``: the true outcome of a logged prediction, once the tenant knows it.
  The composite foreign key means an actual can only point at the tenant's own prediction.
* ``monitoring_runs``: one row per monitor job run per model (the full report as JSON).
* ``model_alerts``: what the monitor found. At most one open alert per (model, kind, key), so a
  condition that persists updates its alert instead of piling up new ones.
"""

from alembic import op

revision = "0009"
down_revision = "0008"

UP = [
    """
    CREATE TABLE prediction_log (
        id          BIGSERIAL PRIMARY KEY,
        tenant_id   TEXT NOT NULL REFERENCES tenants (id),
        model_id    TEXT NOT NULL CHECK (model_id ~ '^[0-9a-f]{32}$'),
        model_name  TEXT,
        version     INTEGER,
        features    JSONB NOT NULL,
        prediction  JSONB NOT NULL,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (id, tenant_id)
    )
    """,
    "CREATE INDEX prediction_log_model_idx ON prediction_log (tenant_id, model_id, created_at)",
    "CREATE INDEX prediction_log_age_idx ON prediction_log (created_at)",
    """
    CREATE TABLE prediction_actuals (
        prediction_id BIGINT PRIMARY KEY,
        tenant_id     TEXT NOT NULL,
        actual        JSONB NOT NULL,
        recorded_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
        FOREIGN KEY (prediction_id, tenant_id)
            REFERENCES prediction_log (id, tenant_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE monitoring_runs (
        id          BIGSERIAL PRIMARY KEY,
        tenant_id   TEXT NOT NULL REFERENCES tenants (id),
        model_name  TEXT NOT NULL,
        model_id    TEXT NOT NULL CHECK (model_id ~ '^[0-9a-f]{32}$'),
        version     INTEGER NOT NULL,
        job_id      BIGINT,
        status      TEXT NOT NULL CHECK (status IN ('ok', 'insufficient_data')),
        drift       BOOLEAN,
        n_rows      INTEGER NOT NULL,
        n_actuals   INTEGER NOT NULL,
        report      JSONB NOT NULL,
        ran_at      TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX monitoring_runs_idx ON monitoring_runs (tenant_id, model_name, id)",
    """
    CREATE TABLE model_alerts (
        id              BIGSERIAL PRIMARY KEY,
        tenant_id       TEXT NOT NULL REFERENCES tenants (id),
        model_name      TEXT NOT NULL,
        model_id        TEXT NOT NULL CHECK (model_id ~ '^[0-9a-f]{32}$'),
        kind            TEXT NOT NULL CHECK (kind IN
            ('drift', 'prediction_shift', 'input_quality', 'performance', 'retrain_recommended')),
        key             TEXT NOT NULL DEFAULT '',
        severity        TEXT NOT NULL CHECK (severity IN ('warning', 'critical')),
        message         TEXT NOT NULL,
        details         JSONB NOT NULL DEFAULT '{}',
        status          TEXT NOT NULL DEFAULT 'open'
            CHECK (status IN ('open', 'acknowledged', 'resolved')),
        acknowledged_by TEXT,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        resolved_at     TIMESTAMPTZ
    )
    """,
    "CREATE UNIQUE INDEX model_alerts_one_live_idx "
    "ON model_alerts (tenant_id, model_id, kind, key) "
    "WHERE status IN ('open', 'acknowledged')",
    "CREATE INDEX model_alerts_idx ON model_alerts (tenant_id, model_name, status)",
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    for t in ("model_alerts", "monitoring_runs", "prediction_actuals", "prediction_log"):
        op.execute(f"DROP TABLE {t}")
