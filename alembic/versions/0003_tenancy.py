"""tenants, users, api_keys; jobs.tenant_id; tenant foreign keys

Revision ID: 0003
Revises: 0002

Every tenant id already used by existing rows (datasets, objects, job payloads, plus
'default') becomes a tenants row first, so the new foreign keys hold for old data.
Tenants created by this migration have no job limits (NULL), which keeps legacy and
development behaviour unchanged; tenants created later get the configured defaults.
"""

from alembic import op

revision = "0003"
down_revision = "0002"

TENANT_RE = r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$"
HEX32 = r"^[0-9a-f]{32}$"

UP = [
    f"""
    CREATE TABLE tenants (
        id                  TEXT PRIMARY KEY CHECK (id ~ '{TENANT_RE}'),
        name                TEXT NOT NULL,
        max_concurrent_jobs INT CHECK (max_concurrent_jobs > 0),
        max_queued_jobs     INT CHECK (max_queued_jobs > 0),
        created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    INSERT INTO tenants (id, name)
    SELECT DISTINCT t, t FROM (
        SELECT tenant_id AS t FROM datasets
        UNION SELECT tenant_id FROM objects
        UNION SELECT COALESCE(payload->>'tenant_id', 'default') FROM jobs
        UNION SELECT 'default'
    ) s
    """,
    f"""
    CREATE TABLE users (
        id          TEXT PRIMARY KEY CHECK (id ~ '{HEX32}'),
        tenant_id   TEXT NOT NULL REFERENCES tenants(id),
        email       TEXT NOT NULL CHECK (length(email) BETWEEN 3 AND 254),
        role        TEXT NOT NULL CHECK (role IN ('owner', 'admin', 'member')),
        disabled_at TIMESTAMPTZ,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (id, tenant_id)
    )
    """,
    "CREATE UNIQUE INDEX users_tenant_email_idx ON users (tenant_id, lower(email))",
    f"""
    CREATE TABLE api_keys (
        id            TEXT PRIMARY KEY CHECK (id ~ '{HEX32}'),
        tenant_id     TEXT NOT NULL,
        user_id       TEXT NOT NULL,
        name          TEXT NOT NULL,
        secret_sha256 TEXT NOT NULL CHECK (secret_sha256 ~ '^[0-9a-f]{{64}}$'),
        created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_used_at  TIMESTAMPTZ,
        expires_at    TIMESTAMPTZ,
        revoked_at    TIMESTAMPTZ,
        -- a key always belongs to a user of the same tenant
        FOREIGN KEY (user_id, tenant_id) REFERENCES users (id, tenant_id)
    )
    """,
    "CREATE INDEX api_keys_tenant_idx ON api_keys (tenant_id, user_id)",
    "ALTER TABLE jobs ADD COLUMN tenant_id TEXT",
    "UPDATE jobs SET tenant_id = COALESCE(payload->>'tenant_id', 'default')",
    "ALTER TABLE jobs ALTER COLUMN tenant_id SET NOT NULL",
    "ALTER TABLE jobs ADD CONSTRAINT jobs_tenant_fk FOREIGN KEY (tenant_id) REFERENCES tenants(id)",
    "CREATE INDEX jobs_tenant_status_idx ON jobs (tenant_id, status)",
    "ALTER TABLE datasets ADD CONSTRAINT datasets_tenant_fk "
    "FOREIGN KEY (tenant_id) REFERENCES tenants(id)",
    "ALTER TABLE objects ADD CONSTRAINT objects_tenant_fk "
    "FOREIGN KEY (tenant_id) REFERENCES tenants(id)",
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("ALTER TABLE objects DROP CONSTRAINT objects_tenant_fk")
    op.execute("ALTER TABLE datasets DROP CONSTRAINT datasets_tenant_fk")
    op.execute("ALTER TABLE jobs DROP COLUMN tenant_id")
    op.execute("DROP TABLE api_keys")
    op.execute("DROP TABLE users")
    op.execute("DROP TABLE tenants")
