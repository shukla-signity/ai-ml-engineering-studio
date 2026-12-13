"""objects (content hashes) and datasets

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision = "0002"
down_revision = "0001"

UP = [
    """
    CREATE TABLE objects (
        key        TEXT PRIMARY KEY,
        tenant_id  TEXT NOT NULL,
        sha256     TEXT NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
        size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX objects_tenant_idx ON objects (tenant_id)",
    """
    CREATE TABLE datasets (
        id         TEXT PRIMARY KEY CHECK (id ~ '^[0-9a-f]{32}$'),
        tenant_id  TEXT NOT NULL,
        name       TEXT NOT NULL,
        row_count  BIGINT NOT NULL,
        profile    JSONB NOT NULL,
        object_key TEXT NOT NULL REFERENCES objects(key),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX datasets_tenant_idx ON datasets (tenant_id, created_at DESC)",
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP TABLE datasets")
    op.execute("DROP TABLE objects")
