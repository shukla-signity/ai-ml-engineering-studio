"""Tenants, users and API keys.

An API key looks like ``studio_<key id: 32 hex>_<secret: 43 url-safe chars>``. The key id
is a lookup handle and may appear in logs and URLs; the secret never does. Only the
SHA-256 of the secret is stored. That is enough for a 256-bit random secret: nobody can
brute-force it, so a slow password hash (argon2, bcrypt) would add cost and no safety.
Comparison is constant-time.

Roles, within one tenant: owner > admin > member. A user may only grant roles up to
their own. Tenants are created with the CLI (``python -m studio.admin``) by whoever operates
the deployment. People sign in with email and password (``studio.login``); API keys remain
for scripts.
"""

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

import psycopg
from psycopg.rows import dict_row

from studio.storage.keys import InvalidKeyError, check_id, new_id, validate_tenant_id

Role = Literal["owner", "admin", "member"]
ROLE_RANK: dict[str, int] = {"member": 1, "admin": 2, "owner": 3}
KEY_PREFIX = "studio_"
_KEY = re.compile(r"studio_([0-9a-f]{32})_([A-Za-z0-9_-]{43})", re.ASCII)
_EMAIL = re.compile(r"[^@\s]{1,64}@[^@\s]{1,189}\.[^@\s]{1,60}")
LAST_USED_RESOLUTION = timedelta(minutes=1)  # don't write to the DB on every request


class AuthError(ValueError):
    """A request to change tenants, users or keys is not allowed or not valid.
    The message is safe to show to the caller."""


class Forbidden(Exception):
    """The caller is authenticated but may not do this. Not a PermissionError: those are
    also raised by the filesystem, and must never be reported to a client as a 403."""


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    user_id: str
    email: str
    role: str
    key_id: str | None = None  # set when the request used an API key
    session_id: str | None = None  # set when it used a sign-in session
    csrf_token: str | None = None  # a session's token, which state-changing requests must echo
    suspended: bool = False  # the platform owner has suspended this workspace

    def at_least(self, role: str) -> bool:
        return ROLE_RANK[self.role] >= ROLE_RANK[role]


@dataclass(frozen=True)
class NewKey:
    key_id: str
    plaintext: str  # shown to the user exactly once


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def generate_key() -> tuple[str, str, str]:
    """Returns (key id, plaintext key, sha256 of the secret)."""
    key_id, secret = new_id(), secrets.token_urlsafe(32)
    return key_id, f"{KEY_PREFIX}{key_id}_{secret}", _hash(secret)


def parse_key(plaintext: str) -> tuple[str, str] | None:
    m = _KEY.fullmatch(plaintext or "")
    return (m.group(1), m.group(2)) if m else None


def check_email(email: str) -> str:
    email = (email or "").strip()
    if not _EMAIL.fullmatch(email):
        raise AuthError("invalid email address")
    return email


def check_role(role: str) -> str:
    if role not in ROLE_RANK:
        raise AuthError(f"role must be one of {sorted(ROLE_RANK)}")
    return role


class AuthRepo:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    # ---- authentication ---------------------------------------------------

    def authenticate(self, plaintext: str) -> Principal | None:
        """The principal for a presented key, or None for any kind of failure (unknown,
        wrong secret, revoked, expired, disabled user). Callers must not say which."""
        parsed = parse_key(plaintext)
        if parsed is None:
            return None
        key_id, secret = parsed
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT k.id, k.secret_sha256, k.tenant_id, k.user_id, k.last_used_at,
                       u.email, u.role, t.suspended_at IS NOT NULL AS suspended,
                       (k.revoked_at IS NULL AND u.disabled_at IS NULL
                        AND (k.expires_at IS NULL OR k.expires_at > now())) AS usable,
                       now() AS now
                FROM api_keys k JOIN users u ON u.id = k.user_id AND u.tenant_id = k.tenant_id
                JOIN tenants t ON t.id = k.tenant_id
                WHERE k.id = %s
                """,
                (key_id,),
            ).fetchone()
            # Compare even when the row is missing, so timing doesn't reveal valid key ids.
            expected = row["secret_sha256"] if row else _hash("")
            ok = hmac.compare_digest(expected, _hash(secret))
            if not (row and ok and row["usable"]):
                return None
            last = row["last_used_at"]
            if last is None or row["now"] - last > LAST_USED_RESOLUTION:
                conn.execute("UPDATE api_keys SET last_used_at = now() WHERE id = %s", (key_id,))
        return Principal(
            row["tenant_id"],
            row["user_id"],
            row["email"],
            row["role"],
            key_id,
            suspended=row["suspended"],
        )

    # ---- tenants (operator, via CLI) -----------------------------------------

    def create_tenant(
        self,
        tenant_id: str,
        name: str,
        owner_email: str,
        max_concurrent_jobs: int | None,
        max_queued_jobs: int | None,
    ) -> tuple[dict[str, Any], NewKey]:
        try:
            validate_tenant_id(tenant_id)
        except InvalidKeyError as exc:
            raise AuthError(
                "tenant id must be 1-63 lower-case letters, digits or '-', "
                "not starting or ending with '-'"
            ) from exc
        email = check_email(owner_email)
        with self._connect() as conn, conn.transaction():
            try:
                conn.execute(
                    "INSERT INTO tenants (id, name, max_concurrent_jobs, max_queued_jobs) "
                    "VALUES (%s, %s, %s, %s)",
                    (tenant_id, name.strip() or tenant_id, max_concurrent_jobs, max_queued_jobs),
                )
            except psycopg.errors.UniqueViolation as exc:
                raise AuthError(f"tenant '{tenant_id}' already exists") from exc
            user = self._insert_user(conn, tenant_id, email, "owner")
            key = self._insert_key(conn, tenant_id, user["id"], "initial owner key", None)
        return user, key

    def get_tenant(self, tenant_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute("SELECT * FROM tenants WHERE id = %s", (tenant_id,)).fetchone()

    def storage(self, tenant_id: str) -> tuple[int, int | None]:
        """(bytes stored for this tenant, its quota or None). Every object counts."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT t.max_storage_bytes AS lim, "
                "COALESCE((SELECT sum(size_bytes) FROM objects WHERE tenant_id = t.id), 0) AS used "
                "FROM tenants t WHERE t.id = %s",
                (tenant_id,),
            ).fetchone()
        return (int(row["used"]), row["lim"]) if row else (0, None)

    # ---- users ---------------------------------------------------------------

    def _insert_user(self, conn, tenant_id: str, email: str, role: str) -> dict[str, Any]:
        try:
            return conn.execute(
                "INSERT INTO users (id, tenant_id, email, role) VALUES (%s, %s, %s, %s) "
                "RETURNING id, tenant_id, email, role, disabled_at, created_at",
                (new_id(), tenant_id, email, role),
            ).fetchone()
        except psycopg.errors.UniqueViolation as exc:
            raise AuthError(f"a user with email {email} already exists") from exc

    def create_user(self, actor: Principal, email: str, role: str) -> tuple[dict[str, Any], NewKey]:
        email, role = check_email(email), check_role(role)
        if not actor.at_least("admin"):
            raise Forbidden("only an owner or admin can add users")
        if ROLE_RANK[role] > ROLE_RANK[actor.role]:
            raise Forbidden(f"a {actor.role} cannot grant the {role} role")
        with self._connect() as conn, conn.transaction():
            user = self._insert_user(conn, actor.tenant_id, email, role)
            key = self._insert_key(conn, actor.tenant_id, user["id"], "initial key", None)
        return user, key

    def list_users(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT id, tenant_id, email, role, disabled_at, created_at FROM users "
                "WHERE tenant_id = %s ORDER BY created_at, id",
                (tenant_id,),
            ).fetchall()

    def get_user(self, tenant_id: str, user_id: str) -> dict[str, Any] | None:
        check_id(user_id)
        with self._connect() as conn:
            return conn.execute(
                "SELECT id, tenant_id, email, role, disabled_at, created_at FROM users "
                "WHERE tenant_id = %s AND id = %s",
                (tenant_id, user_id),
            ).fetchone()

    def disable_user(self, actor: Principal, user_id: str) -> bool:
        """Disable a user of the actor's tenant and revoke all their keys. False if the
        user doesn't exist in this tenant (or is already disabled)."""
        if not actor.at_least("admin"):
            raise Forbidden("only an owner or admin can remove users")
        target = self.get_user(actor.tenant_id, user_id)
        if target is None or target["disabled_at"] is not None:
            return False
        if target["id"] == actor.user_id:
            raise AuthError("you cannot remove yourself")
        if ROLE_RANK[target["role"]] > ROLE_RANK[actor.role]:
            raise Forbidden(f"a {actor.role} cannot remove a {target['role']}")
        with self._connect() as conn, conn.transaction():
            conn.execute(
                "UPDATE users SET disabled_at = now() WHERE id = %s AND tenant_id = %s",
                (user_id, actor.tenant_id),
            )
            conn.execute(
                "UPDATE api_keys SET revoked_at = now() "
                "WHERE user_id = %s AND tenant_id = %s AND revoked_at IS NULL",
                (user_id, actor.tenant_id),
            )
            conn.execute(
                "UPDATE sessions SET revoked_at = now() WHERE kind = 'tenant_user' "
                "AND subject_id = %s AND tenant_id = %s AND revoked_at IS NULL",
                (user_id, actor.tenant_id),
            )
        return True

    # ---- keys ----------------------------------------------------------------

    def _insert_key(
        self, conn, tenant_id: str, user_id: str, name: str, expires_at: datetime | None
    ) -> NewKey:
        key_id, plaintext, digest = generate_key()
        conn.execute(
            "INSERT INTO api_keys (id, tenant_id, user_id, name, secret_sha256, expires_at) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (key_id, tenant_id, user_id, name, digest, expires_at),
        )
        return NewKey(key_id, plaintext)

    def create_key(self, actor: Principal, name: str, expires_in_days: int | None) -> NewKey:
        expires_at = None
        if expires_in_days is not None:
            with self._connect() as conn:
                now = conn.execute("SELECT now() AS t").fetchone()["t"]
            expires_at = now + timedelta(days=expires_in_days)
        with self._connect() as conn:
            return self._insert_key(conn, actor.tenant_id, actor.user_id, name, expires_at)

    def list_keys(self, actor: Principal) -> list[dict[str, Any]]:
        """Admins see every key in the tenant; members see their own. Never the hash."""
        sql = (
            "SELECT k.id, k.user_id, u.email, k.name, k.created_at, k.last_used_at, "
            "k.expires_at, k.revoked_at FROM api_keys k JOIN users u ON u.id = k.user_id "
            "WHERE k.tenant_id = %s"
        )
        params: tuple = (actor.tenant_id,)
        if not actor.at_least("admin"):
            sql += " AND k.user_id = %s"
            params += (actor.user_id,)
        with self._connect() as conn:
            return conn.execute(sql + " ORDER BY k.created_at, k.id", params).fetchall()

    def revoke_key(self, actor: Principal, key_id: str) -> bool:
        """Revoke a key the actor may manage. False if it is not visible to the actor,
        so another tenant's key and a missing key look the same."""
        check_id(key_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT k.user_id, u.role FROM api_keys k JOIN users u ON u.id = k.user_id "
                "WHERE k.id = %s AND k.tenant_id = %s AND k.revoked_at IS NULL",
                (key_id, actor.tenant_id),
            ).fetchone()
            if row is None:
                return False
            own = row["user_id"] == actor.user_id
            if not own:
                if not actor.at_least("admin"):
                    return False  # a member can't see other users' keys at all
                if ROLE_RANK[row["role"]] > ROLE_RANK[actor.role]:
                    raise Forbidden(f"a {actor.role} cannot revoke an {row['role']}'s key")
            conn.execute(
                "UPDATE api_keys SET revoked_at = now() WHERE id = %s AND tenant_id = %s",
                (key_id, actor.tenant_id),
            )
        return True
