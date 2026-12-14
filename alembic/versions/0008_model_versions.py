"""model versions, dataset versions, champion/challenger comparison (Phase 5D)

Revision ID: 0008
Revises: 0007

* ``datasets`` gain ``parent_id`` / ``version`` / ``append_info``: appending rows to a dataset
  creates a new dataset that points at the one it grew from. The composite foreign key makes a
  parent in another tenant impossible.
* ``experiments.comparison``: how a retrained model scored against the production model on
  the new model's held-out test set (null when there was no champion).
* ``model_versions``: one row per finished training run, grouped by a tenant-chosen model name.
  A partial unique index allows at most one ``production`` version per (tenant, name).
* ``model_version_events``: who registered, promoted or rolled back what, and why.
"""

from alembic import op

revision = "0008"
down_revision = "0007"

UP = [
    "ALTER TABLE datasets ADD COLUMN parent_id TEXT",
    "ALTER TABLE datasets ADD COLUMN version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1)",
    "ALTER TABLE datasets ADD COLUMN append_info JSONB",
    "ALTER TABLE datasets ADD CONSTRAINT datasets_parent_fk "
    "FOREIGN KEY (parent_id, tenant_id) REFERENCES datasets (id, tenant_id)",
    "ALTER TABLE datasets ADD CONSTRAINT datasets_parent_not_self CHECK (parent_id <> id)",
    "CREATE INDEX datasets_parent_idx ON datasets (tenant_id, parent_id)",
    "ALTER TABLE experiments ADD COLUMN comparison JSONB",
    """
    CREATE TABLE model_versions (
        id              BIGSERIAL PRIMARY KEY,
        tenant_id       TEXT NOT NULL REFERENCES tenants (id),
        model_name      TEXT NOT NULL CHECK (model_name ~ '^[a-z0-9][a-z0-9._-]{0,62}$'
                                              AND model_name !~ '^[0-9a-f]{32}$'),
        version         INTEGER NOT NULL CHECK (version >= 1),
        model_id        TEXT NOT NULL CHECK (model_id ~ '^[0-9a-f]{32}$'),
        job_id          BIGINT NOT NULL,
        experiment_id   BIGINT REFERENCES experiments (id) ON DELETE SET NULL,
        dataset_id      TEXT NOT NULL,
        task_type       TEXT NOT NULL,
        target          TEXT,
        primary_metric  TEXT NOT NULL,
        feature_config  JSONB NOT NULL,
        metrics         JSONB NOT NULL,
        comparison      JSONB,
        gate_passed     BOOLEAN NOT NULL,
        artifact_key    TEXT NOT NULL,
        artifact_sha256 TEXT NOT NULL CHECK (artifact_sha256 ~ '^[0-9a-f]{64}$'),
        status          TEXT NOT NULL
            CHECK (status IN ('candidate', 'production', 'archived', 'rejected')),
        promoted_at     TIMESTAMPTZ,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (tenant_id, model_name, version),
        UNIQUE (tenant_id, model_id),
        -- a model that failed its gate can never be production
        CHECK (NOT (status = 'production' AND NOT gate_passed)),
        CHECK (NOT (status = 'rejected' AND gate_passed)),
        CHECK (status <> 'production' OR promoted_at IS NOT NULL)
    )
    """,
    "CREATE UNIQUE INDEX model_versions_one_production_idx "
    "ON model_versions (tenant_id, model_name) WHERE status = 'production'",
    "CREATE INDEX model_versions_dataset_idx ON model_versions (tenant_id, dataset_id)",
    """
    CREATE TABLE model_version_events (
        id           BIGSERIAL PRIMARY KEY,
        tenant_id    TEXT NOT NULL REFERENCES tenants (id),
        model_name   TEXT NOT NULL,
        version      INTEGER NOT NULL,
        action       TEXT NOT NULL CHECK (action IN ('register', 'promote', 'rollback')),
        from_version INTEGER,
        actor        TEXT,
        reason       TEXT,
        forced       BOOLEAN NOT NULL DEFAULT false,
        created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
        FOREIGN KEY (tenant_id, model_name, version)
            REFERENCES model_versions (tenant_id, model_name, version) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX model_version_events_idx ON model_version_events (tenant_id, model_name, id)",
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP TABLE model_version_events")
    op.execute("DROP TABLE model_versions")
    op.execute("ALTER TABLE experiments DROP COLUMN comparison")
    op.execute("ALTER TABLE datasets DROP CONSTRAINT datasets_parent_not_self")
    op.execute("ALTER TABLE datasets DROP CONSTRAINT datasets_parent_fk")
    op.execute("DROP INDEX datasets_parent_idx")
    op.execute("ALTER TABLE datasets DROP COLUMN append_info")
    op.execute("ALTER TABLE datasets DROP COLUMN version")
    op.execute("ALTER TABLE datasets DROP COLUMN parent_id")
