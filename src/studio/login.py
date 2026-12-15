"""Sign-in: passwords, browser sessions, invites, and the audit log of who did what.

* Passwords are hashed with argon2id. A session cookie holds a random 256-bit token; only its
  SHA-256 is stored, so a leaked database cannot be replayed as cookies.
* A session has an idle limit and an absolute limit, and can be revoked at any time.
* Every failed sign-in looks the same (and costs the same time), whether the email exists, the
  password is wrong, or the user is disabled.
* Failed attempts are counted per email and per address in Postgres, so there is no extra
  service to run. Past the limit, attempts are refused for everyone until failures age out.
* Invites are one-time links. An invite either adds a new user or sets a password for an
  existing one (that is also how a forgotten password is recovered).
"""

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import psycopg
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from psycopg.rows import dict_row

from studio.auth import ROLE_RANK, AuthError, Forbidden, Principal, check_email, check_role
from studio.config import Settings
from studio.storage.keys import check_id, new_id

MIN_PASSWORD = 12
MAX_PASSWORD = 256  # argon2 cost grows with input; don't hash megabytes
LAST_SEEN_RESOLUTION = timedelta(minutes=1)

# A short list of the passwords people actually choose once they are told to use 12 characters.
COMMON_PASSWORDS = frozenset(
    """
    password1234 password12345 passwordpassword 123456789012 1234567890123 12345678901234
    qwertyuiop12 qwertyuiopas qwertyuiop123 qwerty123456 qwertyuiop[] asdfghjkl123 asdfghjklqwe
    iloveyou1234 iloveyou12345 letmein12345 welcome12345 welcome1234! administrator admin1234567
    changeme1234 changemenow1 123123123123 111111111111 000000000000 abcdefghijkl abcd12345678
    abc123456789 1q2w3e4r5t6y 1qaz2wsx3edc 1q2w3e4r5t6y7u password!234 passw0rd1234 p@ssw0rd1234
    football1234 baseball1234 superman1234 trustno1trustno1 monkey123456 dragon123456
    letmeinletmein mypassword123 mypassword1234 thisisapassword supersecret123 secretsecret
    """.split()
)

_hasher = PasswordHasher()
# Verified when no real hash exists, so unknown emails take as long as wrong passwords.
_DUMMY_HASH = _hasher.hash("studio-dummy-password-for-timing")


class LoginFailed(Exception):
    """Wrong email or password (or disabled user). Deliberately says nothing more."""


class TooManyAttempts(Exception):
    def __init__(self, retry_after_s: int):
        super().__init__("too many sign-in attempts; try again later")
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class NewSession:
    token: str  # the cookie value; shown once
    principal: Principal
    max_age_s: int


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def check_password(password: str, email: str = "") -> str:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD:
        raise AuthError(f"the password must be at least {MIN_PASSWORD} characters")
    if len(password) > MAX_PASSWORD:
        raise AuthError(f"the password must be at most {MAX_PASSWORD} characters")
    if len(set(password)) < 4:
        raise AuthError("that password is too repetitive")
    if password.lower() in COMMON_PASSWORDS:
        raise AuthError("that password is too common; choose another")
    if email and password.lower() in (email.lower(), email.lower().split("@")[0]):
        raise AuthError("the password must not be your email")
    return password


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(stored_hash: str | None, password: str) -> bool:
    """Always does one argon2 verification, so timing doesn't show whether a hash existed."""
    try:
        _hasher.verify(stored_hash or _DUMMY_HASH, password[:MAX_PASSWORD])
        return stored_hash is not None
    except (VerificationError, InvalidHashError):
        return False


class LoginRepo:
    def __init__(self, dsn: str, settings: Settings):
        self.dsn, self.s = dsn, settings

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    # ---- audit -----------------------------------------------------------------

    @staticmethod
    def audit(conn, tenant_id: str, actor: str, action: str, detail: dict | None = None, ip=None):
        conn.execute(
            "INSERT INTO tenant_audit (tenant_id, actor, action, detail, ip) "
            "VALUES (%s, %s, %s, %s, %s)",
            (tenant_id, actor, action, json.dumps(detail or {}), ip),
        )

    def audit_log(self, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT id, at, actor, action, detail, ip FROM tenant_audit "
                "WHERE tenant_id = %s ORDER BY id DESC LIMIT %s",
                (tenant_id, max(1, min(limit, 500))),
            ).fetchall()

    # ---- throttling ------------------------------------------------------------

    def _check_throttle(self, conn, email: str, ip: str) -> None:
        window = timedelta(minutes=self.s.login_window_minutes)
        for scope, key, limit in (
            ("email", email, self.s.login_max_failures_email),
            ("ip", ip, self.s.login_max_failures_ip),
        ):
            rows = conn.execute(
                "SELECT at FROM login_failures WHERE scope = %s AND key = %s "
                "AND at > now() - %s ORDER BY at DESC LIMIT %s",
                (scope, key, window, limit),
            ).fetchall()
            if len(rows) >= limit:
                now = conn.execute("SELECT now() AS t").fetchone()["t"]
                wait = (rows[-1]["at"] + window - now).total_seconds()
                raise TooManyAttempts(max(1, int(wait) + 1))

    def _record_failure(self, conn, email: str, ip: str) -> None:
        conn.execute(
            "INSERT INTO login_failures (scope, key) VALUES ('email', %s), ('ip', %s)",
            (email, ip),
        )
        conn.execute("DELETE FROM login_failures WHERE at < now() - interval '1 day'")

    # ---- sessions --------------------------------------------------------------

    def _new_session(self, conn, user: dict[str, Any], ip: str | None, ua: str | None):
        token, csrf, sid = secrets.token_urlsafe(32), secrets.token_urlsafe(32), new_id()
        max_age = int(timedelta(days=self.s.session_absolute_days).total_seconds())
        conn.execute(
            "INSERT INTO sessions (id, kind, subject_id, tenant_id, token_sha256, csrf_token, "
            "expires_at, ip, user_agent) VALUES (%s, 'tenant_user', %s, %s, %s, %s, "
            "now() + %s, %s, %s)",
            (sid, user["id"], user["tenant_id"], _sha(token), csrf, timedelta(seconds=max_age),
             ip, (ua or "")[:300]),
        )  # fmt: skip
        principal = Principal(
            user["tenant_id"], user["id"], user["email"], user["role"],
            session_id=sid, csrf_token=csrf,
        )  # fmt: skip
        return NewSession(token, principal, max_age)

    def login(self, email: str, password: str, ip: str, user_agent: str | None) -> NewSession:
        email = (email or "").strip().lower()[:254]
        password = password if isinstance(password, str) else ""
        with self._connect() as conn:
            self._check_throttle(conn, email, ip)
            user = conn.execute(
                "SELECT id, tenant_id, email, role, disabled_at, password_hash FROM users "
                "WHERE lower(email) = %s",
                (email,),
            ).fetchone()
            ok = verify_password(user["password_hash"] if user else None, password)
            if not (ok and user and user["disabled_at"] is None):
                self._record_failure(conn, email, ip)
                raise LoginFailed
            conn.execute("DELETE FROM login_failures WHERE scope = 'email' AND key = %s", (email,))
            session = self._new_session(conn, user, ip, user_agent)
            self.audit(conn, user["tenant_id"], user["email"], "login", ip=ip)
        return session

    def authenticate_session(self, token: str) -> Principal | None:
        if not token or len(token) > 200:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.id, s.csrf_token, s.last_seen_at, u.id AS user_id, u.tenant_id,
                       u.email, u.role, t.suspended_at IS NOT NULL AS suspended, now() AS now
                FROM sessions s
                JOIN users u ON u.id = s.subject_id AND u.tenant_id = s.tenant_id
                JOIN tenants t ON t.id = s.tenant_id
                WHERE s.token_sha256 = %s AND s.kind = 'tenant_user' AND s.revoked_at IS NULL
                  AND s.expires_at > now() AND s.last_seen_at > now() - %s
                  AND u.disabled_at IS NULL
                """,
                (_sha(token), timedelta(hours=self.s.session_idle_hours)),
            ).fetchone()
            if row is None:
                return None
            if row["now"] - row["last_seen_at"] > LAST_SEEN_RESOLUTION:
                conn.execute("UPDATE sessions SET last_seen_at = now() WHERE id = %s", (row["id"],))
        return Principal(
            row["tenant_id"], row["user_id"], row["email"], row["role"],
            session_id=row["id"], csrf_token=row["csrf_token"], suspended=row["suspended"],
        )  # fmt: skip

    def logout(self, p: Principal, ip: str | None = None) -> None:
        if p.session_id:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE sessions SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL",
                    (p.session_id,),
                )
                self.audit(conn, p.tenant_id, p.email, "logout", ip=ip)

    @staticmethod
    def _revoke_sessions(conn, user_id: str, tenant_id: str, keep: str | None = None) -> None:
        conn.execute(
            "UPDATE sessions SET revoked_at = now() WHERE kind = 'tenant_user' "
            "AND subject_id = %s AND tenant_id = %s AND revoked_at IS NULL AND id IS DISTINCT "
            "FROM %s",
            (user_id, tenant_id, keep),
        )

    # ---- passwords -------------------------------------------------------------

    def change_password(self, p: Principal, current: str, new: str, ip: str | None = None) -> None:
        check_password(new, p.email)
        with self._connect() as conn, conn.transaction():
            row = conn.execute(
                "SELECT password_hash FROM users WHERE id = %s AND tenant_id = %s FOR UPDATE",
                (p.user_id, p.tenant_id),
            ).fetchone()
            if row is None or not row["password_hash"]:
                raise AuthError("no password is set for this account; ask for a set-password link")
            if not verify_password(row["password_hash"], current or ""):
                raise AuthError("the current password is wrong")
            conn.execute(
                "UPDATE users SET password_hash = %s, password_set_at = now() "
                "WHERE id = %s AND tenant_id = %s",
                (hash_password(new), p.user_id, p.tenant_id),
            )
            self._revoke_sessions(conn, p.user_id, p.tenant_id, keep=p.session_id)
            self.audit(conn, p.tenant_id, p.email, "password.changed", ip=ip)

    # ---- invites ---------------------------------------------------------------

    def create_invite(
        self,
        tenant_id: str,
        email: str,
        role: str,
        actor: Principal | None,
        actor_label: str = "",
        ip: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        """A one-time link for ``email``. If a user with that email already exists in this
        tenant, the link sets (or resets) their password and ``role`` is ignored. Returns
        (invite row, the token, which is not stored and cannot be shown again)."""
        email, role = check_email(email), check_role(role)
        if actor is not None:
            if not actor.at_least("admin"):
                raise Forbidden("only an owner or admin can invite people")
            if actor.tenant_id != tenant_id:
                raise Forbidden("not your workspace")
            if ROLE_RANK[role] > ROLE_RANK[actor.role]:
                raise Forbidden(f"a {actor.role} cannot grant the {role} role")
        label = actor.email if actor else actor_label
        token = secrets.token_urlsafe(32)
        with self._connect() as conn, conn.transaction():
            user = conn.execute(
                "SELECT id, tenant_id, role, disabled_at FROM users WHERE lower(email) = %s",
                (email.lower(),),
            ).fetchone()
            user_id = None
            if user is not None:
                # One message for "belongs to someone else", so this can't be used to find out
                # which addresses are customers of other workspaces.
                if user["tenant_id"] != tenant_id or user["disabled_at"] is not None:
                    raise AuthError("that email can't be invited to this workspace")
                if actor is not None and ROLE_RANK[user["role"]] > ROLE_RANK[actor.role]:
                    raise Forbidden(f"a {actor.role} cannot reset a {user['role']}'s password")
                user_id, role = user["id"], user["role"]
            conn.execute(
                "UPDATE invites SET revoked_at = now() WHERE tenant_id = %s AND lower(email) = %s "
                "AND used_at IS NULL AND revoked_at IS NULL",
                (tenant_id, email.lower()),
            )
            row = conn.execute(
                "INSERT INTO invites (id, tenant_id, email, role, user_id, created_by, "
                "token_sha256, expires_at) VALUES (%s, %s, %s, %s, %s, %s, %s, now() + %s) "
                "RETURNING id, tenant_id, email, role, user_id, created_at, expires_at",
                (new_id(), tenant_id, email, role, user_id, actor.user_id if actor else None,
                 _sha(token), timedelta(days=self.s.invite_days)),
            ).fetchone()  # fmt: skip
            self.audit(
                conn, tenant_id, label, "password.link_issued" if user_id else "invite.created",
                {"email": email, "role": role}, ip,
            )  # fmt: skip
        return row, token

    def link(self, token: str) -> str:
        return f"{self.s.public_url.rstrip('/')}/invite/{token}"

    def list_invites(self, tenant_id: str) -> list[dict[str, Any]]:
        """Invites that can still be used."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT id, email, role, user_id IS NOT NULL AS resets_password, created_at, "
                "expires_at FROM invites WHERE tenant_id = %s AND used_at IS NULL "
                "AND revoked_at IS NULL AND expires_at > now() ORDER BY created_at, id",
                (tenant_id,),
            ).fetchall()

    def revoke_invite(self, actor: Principal, invite_id: str, ip: str | None = None) -> bool:
        check_id(invite_id)
        if not actor.at_least("admin"):
            raise Forbidden("only an owner or admin can cancel invites")
        with self._connect() as conn, conn.transaction():
            row = conn.execute(
                "UPDATE invites SET revoked_at = now() WHERE id = %s AND tenant_id = %s "
                "AND used_at IS NULL AND revoked_at IS NULL RETURNING email",
                (invite_id, actor.tenant_id),
            ).fetchone()
            if row:
                self.audit(conn, actor.tenant_id, actor.email, "invite.revoked",
                           {"email": row["email"]}, ip)  # fmt: skip
        return row is not None

    _VALID_INVITE = (
        "FROM invites i JOIN tenants t ON t.id = i.tenant_id WHERE i.token_sha256 = %s "
        "AND i.used_at IS NULL AND i.revoked_at IS NULL AND i.expires_at > now()"
    )

    def invite_info(self, token: str) -> dict[str, Any] | None:
        if not token or len(token) > 100:
            return None
        with self._connect() as conn:
            return conn.execute(
                "SELECT i.email, i.role, t.name AS workspace, i.expires_at, "
                "i.user_id IS NOT NULL AS resets_password " + self._VALID_INVITE,
                (_sha(token),),
            ).fetchone()

    def accept_invite(
        self, token: str, password: str, ip: str | None, user_agent: str | None
    ) -> NewSession:
        """Use an invite: set the password (creating the user if new) and sign them in. A bad
        password does not use the invite up."""
        if not token or len(token) > 100:
            raise AuthError("this invite link is not valid or has expired")
        with self._connect() as conn, conn.transaction():
            inv = conn.execute(
                "SELECT i.id, i.tenant_id, i.email, i.role, i.user_id " + self._VALID_INVITE
                + " FOR UPDATE OF i",
                (_sha(token),),
            ).fetchone()  # fmt: skip
            if inv is None:
                raise AuthError("this invite link is not valid or has expired")
            check_password(password, inv["email"])
            digest = hash_password(password)
            if inv["user_id"]:
                user = conn.execute(
                    "UPDATE users SET password_hash = %s, password_set_at = now() "
                    "WHERE id = %s AND tenant_id = %s AND disabled_at IS NULL "
                    "RETURNING id, tenant_id, email, role",
                    (digest, inv["user_id"], inv["tenant_id"]),
                ).fetchone()
                if user is None:
                    raise AuthError("this invite link is not valid or has expired")
                self._revoke_sessions(conn, user["id"], user["tenant_id"])
            else:
                try:
                    user = conn.execute(
                        "INSERT INTO users (id, tenant_id, email, role, password_hash, "
                        "password_set_at) VALUES (%s, %s, %s, %s, %s, now()) "
                        "RETURNING id, tenant_id, email, role",
                        (new_id(), inv["tenant_id"], inv["email"], inv["role"], digest),
                    ).fetchone()
                except psycopg.errors.UniqueViolation as exc:
                    raise AuthError("this invite link is not valid or has expired") from exc
            conn.execute("UPDATE invites SET used_at = now() WHERE id = %s", (inv["id"],))
            session = self._new_session(conn, user, ip, user_agent)
            detail = {"role": user["role"], "password_reset": bool(inv["user_id"])}
            self.audit(conn, user["tenant_id"], user["email"], "invite.accepted", detail, ip)
        return session

    def password_link_for(self, email: str) -> tuple[dict[str, Any], str]:
        """Operator recovery: a set-password link for an existing user, logged in that
        tenant's own audit log. This is the only way back in for a locked-out sole owner."""
        email = check_email(email)
        with self._connect() as conn:
            user = conn.execute(
                "SELECT tenant_id, role FROM users WHERE lower(email) = %s AND disabled_at IS NULL",
                (email.lower(),),
            ).fetchone()
        if user is None:
            raise AuthError(f"no active user with email {email}")
        return self.create_invite(user["tenant_id"], email, user["role"], None, "operator")


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())
