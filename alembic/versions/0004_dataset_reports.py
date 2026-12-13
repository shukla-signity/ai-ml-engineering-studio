"""dataset_reports (Phase 5A)

Revision ID: 0004
Revises: 0003

One quality report per (dataset, target, task). Target and task are '' for the report
that needs no target. A composite foreign key to datasets(id, tenant_id) makes a report
of one tenant attached to another tenant's dataset impossible at the database level, and
deleting a dataset deletes its reports.
"""

from alembic import op

revision = "0004"
down_revision = "0003"

UP = [
    "ALTER TABLE datasets ADD CONSTRAINT datasets_id_tenant_uq UNIQUE (id, tenant_id)",
    """
    CREATE TABLE dataset_reports (
        dataset_id TEXT NOT NULL,
        tenant_id  TEXT NOT NULL,
        target     TEXT NOT NULL DEFAULT '',
        task       TEXT NOT NULL DEFAULT '',
        report     JSONB NOT NULL,
        job_id     BIGINT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (dataset_id, target, task),
        CHECK ((target = '') = (task = '')),
        FOREIGN KEY (dataset_id, tenant_id) REFERENCES datasets (id, tenant_id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX dataset_reports_tenant_idx ON dataset_reports (tenant_id, dataset_id)",
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP TABLE dataset_reports")
    op.execute("ALTER TABLE datasets DROP CONSTRAINT datasets_id_tenant_uq")
