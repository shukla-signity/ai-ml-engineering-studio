"""passwords, sessions, invites, login throttling, tenant audit log (Phase 6B)

Revision ID: 0011
Revises: 0010

Login is by email, so an email can belong to one user only: ``users.email`` becomes unique
across tenants (case-insensitive). If two tenants already share an address, this migration
stops and lists them rather than choosing which one to keep.

``sessions`` is written for both kinds of person who will sign in: tenant users now, platform
admins in Phase 6C (``tenant_id`` is NULL for them; the composite foreign key to ``users``
only applies when it is set). Only a SHA-256 of the cookie token is stored.
"""

import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"

HEX32 = r"^[0-9a-f]{32}$"
HEX64 = r"^[0-9a-f]{64}$"


def upgrade() -> None:
    dupes = (
        op.get_bind()
        .execute(
            sa.text(
                "SELECT lower(email) AS email, array_agg(tenant_id ORDER BY tenant_id) AS tenants "
                "FROM users GROUP BY lower(email) HAVING count(*) > 1"
            )
        )
        .fetchall()
    )
    if dupes:
        lines = "; ".join(f"{r.email} in {', '.join(r.tenants)}" for r in dupes)
        raise RuntimeError(
            "Login needs each email to belong to one user, but these addresses are used more "
            f"than once: {lines}. Change or remove the extra users, then run the migration again."
        )
    stmts = [
        "DROP INDEX users_tenant_email_idx",
        "CREATE UNIQUE INDEX users_email_idx ON users (lower(email))",
        "ALTER TABLE users ADD COLUMN password_hash TEXT, ADD COLUMN password_set_at TIMESTAMPTZ",
        f"""
        CREATE TABLE sessions (
            id           TEXT PRIMARY KEY CHECK (id ~ '{HEX32}'),
            kind         TEXT NOT NULL CHECK (kind IN ('tenant_user', 'platform_admin')),
            subject_id   TEXT NOT NULL,
            tenant_id    TEXT REFERENCES tenants(id) ON DELETE CASCADE,
            token_sha256 TEXT NOT NULL UNIQUE CHECK (token_sha256 ~ '{HEX64}'),
            csrf_token   TEXT NOT NULL,
            created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at   TIMESTAMPTZ NOT NULL,
            revoked_at   TIMESTAMPTZ,
            ip           TEXT,
            user_agent   TEXT,
            CHECK ((kind = 'tenant_user') = (tenant_id IS NOT NULL)),
            FOREIGN KEY (subject_id, tenant_id) REFERENCES users (id, tenant_id)
        )
        """,
        "CREATE INDEX sessions_subject_idx ON sessions (kind, subject_id)",
        f"""
        CREATE TABLE invites (
            id           TEXT PRIMARY KEY CHECK (id ~ '{HEX32}'),
            tenant_id    TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            email        TEXT NOT NULL,
            role         TEXT NOT NULL CHECK (role IN ('owner', 'admin', 'member')),
            user_id      TEXT,
            created_by   TEXT,
            token_sha256 TEXT NOT NULL UNIQUE CHECK (token_sha256 ~ '{HEX64}'),
            created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at   TIMESTAMPTZ NOT NULL,
            used_at      TIMESTAMPTZ,
            revoked_at   TIMESTAMPTZ,
            FOREIGN KEY (user_id, tenant_id) REFERENCES users (id, tenant_id)
        )
        """,
        "CREATE INDEX invites_tenant_idx ON invites (tenant_id, created_at)",
        """
        CREATE TABLE login_failures (
            id    BIGSERIAL PRIMARY KEY,
            scope TEXT NOT NULL CHECK (scope IN ('ip', 'email')),
            key   TEXT NOT NULL,
            at    TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        "CREATE INDEX login_failures_idx ON login_failures (scope, key, at)",
        """
        CREATE TABLE tenant_audit (
            id        BIGSERIAL PRIMARY KEY,
            tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
            at        TIMESTAMPTZ NOT NULL DEFAULT now(),
            actor     TEXT NOT NULL,
            action    TEXT NOT NULL,
            detail    JSONB NOT NULL DEFAULT '{}',
            ip        TEXT
        )
        """,
        "CREATE INDEX tenant_audit_idx ON tenant_audit (tenant_id, id DESC)",
    ]
    for stmt in stmts:
        op.execute(stmt)


def downgrade() -> None:
    for t in ("tenant_audit", "login_failures", "invites", "sessions"):
        op.execute(f"DROP TABLE {t}")
    op.execute("DROP INDEX users_email_idx")
    op.execute("ALTER TABLE users DROP COLUMN password_hash, DROP COLUMN password_set_at")
    op.execute("CREATE UNIQUE INDEX users_tenant_email_idx ON users (tenant_id, lower(email))")
