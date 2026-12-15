"""platform owner: admins, suspension, quotas, platform AI provider, usage, audit (Phase 6C)

Revision ID: 0012
Revises: 0011

A platform admin is not a tenant user: separate table, no tenant, TOTP required. Its sessions
live in ``sessions`` with kind 'platform_admin'. Nothing here stores company content: the
console reads only counts, and ``platform_audit`` records every owner action.
"""

from alembic import op

revision = "0012"
down_revision = "0011"

HEX32 = r"^[0-9a-f]{32}$"
HEX64 = r"^[0-9a-f]{64}$"

UP = [
    "ALTER TABLE tenants ADD COLUMN suspended_at TIMESTAMPTZ",
    "ALTER TABLE tenants ADD COLUMN max_storage_bytes BIGINT CHECK (max_storage_bytes > 0)",
    "ALTER TABLE tenants ADD COLUMN platform_ai_allowed BOOLEAN NOT NULL DEFAULT true",
    f"""
    CREATE TABLE platform_admins (
        id               TEXT PRIMARY KEY CHECK (id ~ '{HEX32}'),
        email            TEXT NOT NULL CHECK (length(email) BETWEEN 3 AND 254),
        password_hash    TEXT,
        totp_ciphertext  BYTEA,
        totp_nonce       BYTEA,
        totp_key_version INTEGER,
        totp_enrolled_at TIMESTAMPTZ,
        last_totp_step   BIGINT NOT NULL DEFAULT 0,
        recovery_hashes  TEXT[] NOT NULL DEFAULT '{{}}',
        disabled_at      TIMESTAMPTZ,
        created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE UNIQUE INDEX platform_admins_email_idx ON platform_admins (lower(email))",
    f"""
    CREATE TABLE platform_setup_links (
        id           TEXT PRIMARY KEY CHECK (id ~ '{HEX32}'),
        admin_id     TEXT NOT NULL REFERENCES platform_admins(id) ON DELETE CASCADE,
        token_sha256 TEXT NOT NULL UNIQUE CHECK (token_sha256 ~ '{HEX64}'),
        created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
        expires_at   TIMESTAMPTZ NOT NULL,
        used_at      TIMESTAMPTZ
    )
    """,
    """
    CREATE TABLE platform_llm_config (
        id             INT PRIMARY KEY CHECK (id = 1),
        provider       TEXT NOT NULL,
        model          TEXT NOT NULL,
        ciphertext     BYTEA,
        nonce          BYTEA,
        key_version    INTEGER,
        key_hint       TEXT NOT NULL DEFAULT '',
        enabled        BOOLEAN NOT NULL DEFAULT false,
        last_test_ok   BOOLEAN,
        last_tested_at TIMESTAMPTZ,
        updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_by     TEXT NOT NULL,
        CHECK ((ciphertext IS NULL) = (nonce IS NULL))
    )
    """,
    """
    CREATE TABLE llm_usage (
        tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
        day       DATE NOT NULL,
        source    TEXT NOT NULL CHECK (source IN ('platform', 'tenant')),
        calls     BIGINT NOT NULL DEFAULT 0,
        PRIMARY KEY (tenant_id, day, source)
    )
    """,
    """
    CREATE TABLE platform_audit (
        id        BIGSERIAL PRIMARY KEY,
        at        TIMESTAMPTZ NOT NULL DEFAULT now(),
        actor     TEXT NOT NULL,
        action    TEXT NOT NULL,
        tenant_id TEXT,
        detail    JSONB NOT NULL DEFAULT '{}',
        ip        TEXT
    )
    """,
    "CREATE INDEX platform_audit_idx ON platform_audit (id DESC)",
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    for t in ("platform_audit", "llm_usage", "platform_llm_config", "platform_setup_links"):
        op.execute(f"DROP TABLE {t}")
    op.execute("DROP TABLE platform_admins")
    op.execute("DELETE FROM sessions WHERE kind = 'platform_admin'")
    for c in ("platform_ai_allowed", "max_storage_bytes", "suspended_at"):
        op.execute(f"ALTER TABLE tenants DROP COLUMN {c}")
