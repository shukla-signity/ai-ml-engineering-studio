"""llm_credentials, llm_active_config, llm_config_audit (Phase 5G)

Revision ID: 0006
Revises: 0005

Provider credentials are stored encrypted (AES-256-GCM, bound to tenant and credential id).
Removing a credential deletes its ciphertext and keeps a tombstone row, so the audit trail
still points at something. The audit table never holds key material.
"""

from alembic import op

revision = "0006"
down_revision = "0005"

HEX32 = r"^[0-9a-f]{32}$"

UP = [
    f"""
    CREATE TABLE llm_credentials (
        id              TEXT PRIMARY KEY CHECK (id ~ '{HEX32}'),
        tenant_id       TEXT NOT NULL REFERENCES tenants (id),
        provider        TEXT NOT NULL,
        label           TEXT NOT NULL DEFAULT '',
        ciphertext      BYTEA,
        nonce           BYTEA,
        key_version     INTEGER,
        key_hint        TEXT NOT NULL DEFAULT '',
        status          TEXT NOT NULL CHECK (status IN ('active', 'invalid', 'removed')),
        last_tested_at  TIMESTAMPTZ,
        last_error_code TEXT,
        created_by      TEXT NOT NULL,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        removed_at      TIMESTAMPTZ,
        UNIQUE (id, tenant_id),
        -- a removed credential holds no secret; every other one holds exactly one
        CHECK ((status = 'removed') = (ciphertext IS NULL)),
        CHECK ((ciphertext IS NULL) = (nonce IS NULL))
    )
    """,
    "CREATE INDEX llm_credentials_tenant_idx ON llm_credentials (tenant_id, created_at)",
    """
    CREATE TABLE llm_active_config (
        tenant_id    TEXT NOT NULL REFERENCES tenants (id),
        feature      TEXT NOT NULL,
        credential_id TEXT NOT NULL,
        model        TEXT NOT NULL,
        fallbacks    JSONB NOT NULL DEFAULT '[]',
        updated_by   TEXT NOT NULL,
        updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (tenant_id, feature),
        -- the credential must belong to the same tenant
        FOREIGN KEY (credential_id, tenant_id) REFERENCES llm_credentials (id, tenant_id)
    )
    """,
    """
    CREATE TABLE llm_config_audit (
        id         BIGSERIAL PRIMARY KEY,
        tenant_id  TEXT NOT NULL REFERENCES tenants (id),
        actor      TEXT NOT NULL,
        action     TEXT NOT NULL,
        provider   TEXT,
        model      TEXT,
        detail     JSONB NOT NULL DEFAULT '{}',
        at         TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX llm_config_audit_tenant_idx ON llm_config_audit (tenant_id, id DESC)",
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP TABLE llm_config_audit")
    op.execute("DROP TABLE llm_active_config")
    op.execute("DROP TABLE llm_credentials")
