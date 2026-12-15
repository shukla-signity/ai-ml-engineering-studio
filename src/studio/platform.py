"""The platform owner: who may sign in to the console, and what it can do.

The owner runs the deployment, not the companies on it. Everything here reads or changes a
company's *settings and counts*: its limits, whether it is suspended, how many users, datasets,
models and jobs it has, how much storage it uses and how many AI calls it made. No function in
this module reads a dataset, a model, a prediction, a row, or a company's AI key; there is no
SQL here that touches those tables other than ``count(*)`` and ``sum(size_bytes)``.

Sign-in is email + password + a TOTP code from an authenticator app, set up once from a link
the operator creates with ``python -m studio.admin create-platform-admin``. Recovery codes are
shown once at setup. Every action the owner takes is written to ``platform_audit``.
"""

import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import Any

import psycopg
import pyotp
from psycopg.rows import dict_row

from studio.auth import AuthError, check_email
from studio.config import Settings
from studio.llm.config import LLMConfigManager
from studio.login import (
    LoginFailed,
    LoginRepo,
    NewSession,
    TooManyAttempts,
    check_password,
    hash_password,
    verify_password,
)
from studio.storage.keys import InvalidKeyError, new_id, validate_tenant_id

ISSUER = "AI/ML Engineering Studio"
RECOVERY_CODES = 8
TOTP_SCOPE = "_platform_admin"
LIMIT_FIELDS = ("max_concurrent_jobs", "max_queued_jobs", "max_storage_bytes")


class Conflict(Exception):
    """The request is valid but the current state doesn't allow it (HTTP 409)."""


@dataclass(frozen=True)
class PlatformPrincipal:
    admin_id: str
    email: str
    session_id: str
    csrf_token: str


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _recovery_hash(code: str) -> str:
    return _sha(code.replace("-", "").replace(" ", "").lower())


class PlatformRepo:
    def __init__(self, dsn: str, settings: Settings, llm: LLMConfigManager, logins: LoginRepo):
        self.dsn, self.s, self.llm, self.logins = dsn, settings, llm, logins

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    # ---- audit -----------------------------------------------------------------

    @staticmethod
    def audit(conn, actor: str, action: str, tenant_id=None, detail=None, ip=None) -> None:
        conn.execute(
            "INSERT INTO platform_audit (actor, action, tenant_id, detail, ip) "
            "VALUES (%s, %s, %s, %s, %s)",
            (actor, action, tenant_id, json.dumps(detail or {}), ip),
        )

    def audit_log(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, at, actor, action, tenant_id, detail, ip FROM platform_audit "
                "ORDER BY id DESC LIMIT %s",
                (max(1, min(limit, 1000)),),
            ).fetchall()
        return [{**r, "at": r["at"].isoformat()} for r in rows]

    # ---- the owner's accounts ---------------------------------------------------

    def create_admin_link(self, email: str, operator: str = "operator") -> tuple[dict, str]:
        """A one-time link to set a password and enrol an authenticator. For an existing admin
        this *resets* them: password, authenticator and recovery codes are cleared, and every
        session is ended. Run from the server only."""
        email = check_email(email)
        token = secrets.token_urlsafe(32)
        with self._connect() as conn, conn.transaction():
            admin = conn.execute(
                "SELECT id FROM platform_admins WHERE lower(email) = %s", (email.lower(),)
            ).fetchone()
            if admin is None:
                admin = conn.execute(
                    "INSERT INTO platform_admins (id, email) VALUES (%s, %s) RETURNING id",
                    (new_id(), email),
                ).fetchone()
            else:
                conn.execute(
                    "UPDATE platform_admins SET password_hash = NULL, totp_ciphertext = NULL, "
                    "totp_nonce = NULL, totp_key_version = NULL, totp_enrolled_at = NULL, "
                    "last_totp_step = 0, recovery_hashes = '{}', disabled_at = NULL WHERE id = %s",
                    (admin["id"],),
                )
                conn.execute(
                    "UPDATE sessions SET revoked_at = now() WHERE kind = 'platform_admin' "
                    "AND subject_id = %s AND revoked_at IS NULL",
                    (admin["id"],),
                )
                conn.execute(
                    "UPDATE platform_setup_links SET used_at = now() "
                    "WHERE admin_id = %s AND used_at IS NULL",
                    (admin["id"],),
                )
            conn.execute(
                "INSERT INTO platform_setup_links (id, admin_id, token_sha256, expires_at) "
                "VALUES (%s, %s, %s, now() + %s)",
                (new_id(), admin["id"], _sha(token), timedelta(days=self.s.invite_days)),
            )
            self.audit(conn, operator, "admin.setup_link_issued", detail={"email": email})
        return admin, token

    def setup_link(self, token: str) -> str:
        return f"{self.s.public_url.rstrip('/')}/platform/setup/{token}"

    def _link(self, conn, token: str, *, lock: bool = False) -> dict[str, Any]:
        if not token or len(token) > 100:
            raise AuthError("this setup link is not valid or has expired")
        row = conn.execute(
            "SELECT l.id, a.id AS admin_id, a.email, a.password_hash, a.totp_ciphertext, "
            "a.totp_nonce, a.totp_key_version, a.totp_enrolled_at FROM platform_setup_links l "
            "JOIN platform_admins a ON a.id = l.admin_id WHERE l.token_sha256 = %s "
            "AND l.used_at IS NULL AND l.expires_at > now() AND a.disabled_at IS NULL"
            + (" FOR UPDATE OF l, a" if lock else ""),
            (_sha(token),),
        ).fetchone()
        if row is None:
            raise AuthError("this setup link is not valid or has expired")
        return row

    def setup_start(self, token: str, password: str) -> dict[str, str]:
        """Step 1: choose a password. Returns the authenticator secret to scan or type in."""
        box = self.llm.box()
        with self._connect() as conn, conn.transaction():
            link = self._link(conn, token, lock=True)
            check_password(password, link["email"])
            secret = pyotp.random_base32()
            ct, nonce, version = box.encrypt(secret, TOTP_SCOPE, link["admin_id"])
            conn.execute(
                "UPDATE platform_admins SET password_hash = %s, totp_ciphertext = %s, "
                "totp_nonce = %s, totp_key_version = %s, totp_enrolled_at = NULL WHERE id = %s",
                (hash_password(password), ct, nonce, version, link["admin_id"]),
            )
        uri = pyotp.TOTP(secret).provisioning_uri(name=link["email"], issuer_name=ISSUER)
        return {"email": link["email"], "secret": secret, "otpauth_uri": uri}

    def _secret(self, row: dict[str, Any]) -> str:
        return self.llm.box().decrypt(
            row["totp_ciphertext"],
            row["totp_nonce"],
            row["totp_key_version"],
            TOTP_SCOPE,
            row["admin_id"] if "admin_id" in row else row["id"],
        )

    def setup_confirm(
        self, token: str, code: str, ip: str | None, user_agent: str | None
    ) -> tuple[NewSession, list[str]]:
        """Step 2: prove the authenticator works. Ends setup, returns the recovery codes (once)
        and a signed-in session."""
        with self._connect() as conn, conn.transaction():
            link = self._link(conn, token, lock=True)
            if link["password_hash"] is None or link["totp_ciphertext"] is None:
                raise AuthError("choose a password first")
            step = self._check_totp(self._secret(link), code, 0)
            if step is None:
                raise AuthError("that code is not right; check the time on your phone and retry")
            codes = [
                f"{secrets.token_hex(3)}-{secrets.token_hex(3)}" for _ in range(RECOVERY_CODES)
            ]
            conn.execute(
                "UPDATE platform_admins SET totp_enrolled_at = now(), last_totp_step = %s, "
                "recovery_hashes = %s WHERE id = %s",
                (step, [_recovery_hash(c) for c in codes], link["admin_id"]),
            )
            conn.execute(
                "UPDATE platform_setup_links SET used_at = now() WHERE id = %s", (link["id"],)
            )
            session = self._new_session(conn, link["admin_id"], link["email"], ip, user_agent)
            self.audit(conn, link["email"], "admin.enrolled", ip=ip)
        return session, codes

    @staticmethod
    def _check_totp(secret: str, code: str, last_step: int) -> int | None:
        """The matching time step if ``code`` is valid now (one step either side) and newer
        than the last one accepted, so a code can't be used twice."""
        code = (code or "").strip().replace(" ", "")
        if not (code.isdigit() and len(code) == 6):
            return None
        totp, now = pyotp.TOTP(secret), int(time.time()) // 30
        for step in (now, now - 1, now + 1):
            if step > last_step and hmac.compare_digest(totp.at(step * 30), code):
                return step
        return None

    # ---- sessions ---------------------------------------------------------------

    def _new_session(self, conn, admin_id: str, email: str, ip, ua) -> NewSession:
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        max_age = int(timedelta(hours=self.s.platform_session_absolute_hours).total_seconds())
        sid = new_id()
        conn.execute(
            "INSERT INTO sessions (id, kind, subject_id, tenant_id, token_sha256, csrf_token, "
            "expires_at, ip, user_agent) VALUES (%s, 'platform_admin', %s, NULL, %s, %s, "
            "now() + %s, %s, %s)",
            (sid, admin_id, _sha(token), csrf, timedelta(seconds=max_age), ip, (ua or "")[:300]),
        )
        return NewSession(token, PlatformPrincipal(admin_id, email, sid, csrf), max_age)  # type: ignore[arg-type]

    def login(self, email: str, password: str, code: str, ip: str, ua: str | None) -> NewSession:
        email = (email or "").strip().lower()[:254]
        password = password if isinstance(password, str) else ""
        key = "platform:" + email
        with self._connect() as conn:
            self.logins._check_throttle(conn, key, ip)
            admin = conn.execute(
                "SELECT * FROM platform_admins WHERE lower(email) = %s", (email,)
            ).fetchone()
            ok = verify_password(admin["password_hash"] if admin else None, password)
            ok = ok and admin is not None and admin["disabled_at"] is None
            ok = ok and admin["totp_enrolled_at"] is not None
            if ok:
                ok = self._second_factor(conn, admin, code)
            if not ok:
                self.logins._record_failure(conn, key, ip)
                raise LoginFailed
            conn.execute("DELETE FROM login_failures WHERE scope = 'email' AND key = %s", (key,))
            session = self._new_session(conn, admin["id"], admin["email"], ip, ua)
            self.audit(conn, admin["email"], "admin.login", ip=ip)
        return session

    def _second_factor(self, conn, admin: dict[str, Any], code: str) -> bool:
        step = self._check_totp(self._secret(admin), code, admin["last_totp_step"])
        if step is not None:  # atomically, so two simultaneous uses of one code can't both pass
            return bool(
                conn.execute(
                    "UPDATE platform_admins SET last_totp_step = %s "
                    "WHERE id = %s AND last_totp_step < %s",
                    (step, admin["id"], step),
                ).rowcount
            )
        digest = _recovery_hash(code or "")
        return bool(
            conn.execute(
                "UPDATE platform_admins SET recovery_hashes = array_remove(recovery_hashes, %s) "
                "WHERE id = %s AND %s = ANY(recovery_hashes)",
                (digest, admin["id"], digest),
            ).rowcount
        )

    def authenticate_session(self, token: str) -> PlatformPrincipal | None:
        if not token or len(token) > 200:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.id, s.csrf_token, s.last_seen_at, a.id AS admin_id, a.email, now() AS now
                FROM sessions s JOIN platform_admins a ON a.id = s.subject_id
                WHERE s.token_sha256 = %s AND s.kind = 'platform_admin' AND s.revoked_at IS NULL
                  AND s.expires_at > now() AND s.last_seen_at > now() - %s
                  AND a.disabled_at IS NULL AND a.totp_enrolled_at IS NOT NULL
                """,
                (_sha(token), timedelta(minutes=self.s.platform_session_idle_minutes)),
            ).fetchone()
            if row is None:
                return None
            if row["now"] - row["last_seen_at"] > timedelta(minutes=1):
                conn.execute("UPDATE sessions SET last_seen_at = now() WHERE id = %s", (row["id"],))
        return PlatformPrincipal(row["admin_id"], row["email"], row["id"], row["csrf_token"])

    def logout(self, p: PlatformPrincipal, ip: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE sessions SET revoked_at = now() WHERE id = %s", (p.session_id,))
            self.audit(conn, p.email, "admin.logout", ip=ip)

    # ---- companies: settings and counts only ---------------------------------------------

    _COUNTS = """
        SELECT t.id, t.name, t.created_at, t.suspended_at, t.platform_ai_allowed,
               t.max_concurrent_jobs, t.max_queued_jobs, t.max_storage_bytes,
               (SELECT count(*) FROM users u WHERE u.tenant_id = t.id
                  AND u.disabled_at IS NULL) AS users,
               (SELECT count(*) FROM users u WHERE u.tenant_id = t.id) AS users_ever,
               (SELECT count(*) FROM datasets d WHERE d.tenant_id = t.id) AS datasets,
               (SELECT count(*) FROM jobs j WHERE j.tenant_id = t.id AND j.task_name = 'train'
                  AND j.status = 'done') AS models,
               (SELECT count(*) FROM jobs j WHERE j.tenant_id = t.id
                  AND j.status IN ('todo', 'doing')) AS jobs_active,
               (SELECT count(*) FROM jobs j WHERE j.tenant_id = t.id AND j.status = 'failed'
                  AND j.created_at > now() - interval '30 days') AS jobs_failed_30d,
               (SELECT count(*) FROM jobs j WHERE j.tenant_id = t.id
                  AND j.created_at > now() - interval '30 days') AS jobs_30d,
               COALESCE((SELECT sum(o.size_bytes) FROM objects o WHERE o.tenant_id = t.id),
                        0) AS storage_bytes,
               COALESCE((SELECT sum(calls) FROM llm_usage l WHERE l.tenant_id = t.id
                  AND l.source = 'platform' AND l.day > current_date - 30), 0) AS ai_platform_30d,
               COALESCE((SELECT sum(calls) FROM llm_usage l WHERE l.tenant_id = t.id
                  AND l.source = 'tenant' AND l.day > current_date - 30), 0) AS ai_own_30d,
               EXISTS (SELECT 1 FROM invites i WHERE i.tenant_id = t.id AND i.used_at IS NULL
                  AND i.revoked_at IS NULL AND i.expires_at > now()) AS invite_pending
        FROM tenants t
    """

    @staticmethod
    def _company_view(r: dict[str, Any]) -> dict[str, Any]:
        out = {k: int(v) if isinstance(v, Decimal) else v for k, v in r.items()}
        out["created_at"] = r["created_at"].isoformat()
        out["suspended"] = r["suspended_at"] is not None
        out["suspended_at"] = r["suspended_at"].isoformat() if r["suspended_at"] else None
        out["has_users"] = r["users_ever"] > 0
        out["ai_calls_platform_30d"] = out.pop("ai_platform_30d")
        out["ai_calls_own_30d"] = out.pop("ai_own_30d")
        return out

    def companies(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                self._COUNTS + " WHERE t.id <> 'default' ORDER BY t.created_at, t.id"
            )
            return [self._company_view(r) for r in rows.fetchall()]

    def company(self, tenant_id: str) -> dict[str, Any] | None:
        try:
            validate_tenant_id(tenant_id)
        except InvalidKeyError:
            return None
        with self._connect() as conn:
            row = conn.execute(self._COUNTS + " WHERE t.id = %s", (tenant_id,)).fetchone()
        return self._company_view(row) if row else None

    def usage(self, tenant_id: str) -> dict[str, Any] | None:
        view = self.company(tenant_id)
        if view is None:
            return None
        with self._connect() as conn:
            kinds = conn.execute(
                "SELECT split_part(key, '/', 3) AS kind, sum(size_bytes) AS bytes, "
                "count(*) AS objects "
                "FROM objects WHERE tenant_id = %s GROUP BY 1 ORDER BY 2 DESC",
                (tenant_id,),
            ).fetchall()
            jobs = conn.execute(
                "SELECT status, count(*) AS n FROM jobs WHERE tenant_id = %s "
                "AND created_at > now() - interval '30 days' GROUP BY status",
                (tenant_id,),
            ).fetchall()
        return {
            **view,
            "storage_by_kind": [
                {"kind": k["kind"], "bytes": int(k["bytes"]), "objects": k["objects"]}
                for k in kinds
            ],
            "jobs_by_status_30d": {j["status"]: j["n"] for j in jobs},
        }

    def create_company(
        self,
        actor: str,
        tenant_id: str,
        name: str,
        owner_email: str,
        limits: dict[str, int | None],
        ip: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        try:
            validate_tenant_id(tenant_id)
        except InvalidKeyError as exc:
            raise AuthError(
                "company id must be 1-63 lower-case letters, digits or '-', "
                "not starting or ending with '-'"
            ) from exc
        email = check_email(owner_email)
        with self._connect() as conn, conn.transaction():
            if conn.execute(
                "SELECT 1 FROM users WHERE lower(email) = %s", (email.lower(),)
            ).fetchone():
                raise AuthError("that email can't be invited to a new company")
            try:
                conn.execute(
                    "INSERT INTO tenants (id, name, max_concurrent_jobs, max_queued_jobs, "
                    "max_storage_bytes) VALUES (%s, %s, %s, %s, %s)",
                    (
                        tenant_id,
                        name.strip() or tenant_id,
                        limits.get("max_concurrent_jobs"),
                        limits.get("max_queued_jobs"),
                        limits.get("max_storage_bytes"),
                    ),
                )
            except psycopg.errors.UniqueViolation as exc:
                raise Conflict(f"company '{tenant_id}' already exists") from exc
            self.audit(conn, actor, "company.created", tenant_id, {"owner_email": email}, ip)
        _, token = self.logins.create_invite(tenant_id, email, "owner", None, "platform owner", ip)
        return self.company(tenant_id) or {}, token

    def owner_invite(
        self, actor: str, tenant_id: str, email: str, ip: str | None = None
    ) -> tuple[dict[str, Any], str]:
        """A first-owner invite, only for a company that has no users at all. Anything else is
        refused: the console must never be a way into a company that already has people.
        Recovering a locked-out owner is a server command, not an API."""
        email = check_email(email)
        if self.company(tenant_id) is None:
            raise LookupError(tenant_id)
        with self._connect() as conn:
            if conn.execute(
                "SELECT 1 FROM users WHERE tenant_id = %s LIMIT 1", (tenant_id,)
            ).fetchone():
                raise Conflict(
                    "this company already has users; an owner who is locked out is recovered "
                    "by the operator on the server, not from the console"
                )
            if conn.execute(
                "SELECT 1 FROM users WHERE lower(email) = %s", (email.lower(),)
            ).fetchone():
                raise AuthError("that email can't be invited to this company")
        row, token = self.logins.create_invite(
            tenant_id, email, "owner", None, "platform owner", ip
        )
        with self._connect() as conn:
            self.audit(conn, actor, "company.owner_invited", tenant_id, {"email": email}, ip)
        return row, token

    def update_company(
        self, actor: str, tenant_id: str, changes: dict[str, Any], ip: str | None = None
    ) -> dict[str, Any]:
        allowed = {"name", *LIMIT_FIELDS}
        changes = {k: v for k, v in changes.items() if k in allowed}
        if not changes:
            raise AuthError("nothing to change")
        sets = ", ".join(f"{k} = %s" for k in changes)
        try:
            with self._connect() as conn:
                n = conn.execute(
                    f"UPDATE tenants SET {sets} WHERE id = %s AND id <> 'default'",  # noqa: S608
                    (*changes.values(), tenant_id),
                ).rowcount
                if n:
                    self.audit(conn, actor, "company.updated", tenant_id, changes, ip)
        except psycopg.errors.CheckViolation as exc:
            raise AuthError("limits must be positive numbers") from exc
        if not n:
            raise LookupError(tenant_id)
        return self.company(tenant_id) or {}

    def _set(self, actor, tenant_id, column_sql, action, detail, ip):
        with self._connect() as conn:
            n = conn.execute(
                f"UPDATE tenants SET {column_sql} WHERE id = %s AND id <> 'default'",  # noqa: S608
                (*detail.values(), tenant_id) if detail else (tenant_id,),
            ).rowcount
            if n:
                self.audit(conn, actor, action, tenant_id, detail, ip)
        if not n:
            raise LookupError(tenant_id)
        return self.company(tenant_id) or {}

    def suspend(self, actor: str, tenant_id: str, ip: str | None = None) -> dict[str, Any]:
        return self._set(
            actor,
            tenant_id,
            "suspended_at = COALESCE(suspended_at, now())",
            "company.suspended",
            {},
            ip,
        )

    def reactivate(self, actor: str, tenant_id: str, ip: str | None = None) -> dict[str, Any]:
        return self._set(actor, tenant_id, "suspended_at = NULL", "company.reactivated", {}, ip)

    def set_platform_ai_allowed(
        self, actor: str, tenant_id: str, allowed: bool, ip: str | None = None
    ) -> dict[str, Any]:
        return self._set(
            actor,
            tenant_id,
            "platform_ai_allowed = %s",
            "company.platform_ai_" + ("allowed" if allowed else "blocked"),
            {"platform_ai_allowed": allowed},
            ip,
        )


__all__ = ["PlatformPrincipal", "PlatformRepo", "Conflict", "TooManyAttempts"]
