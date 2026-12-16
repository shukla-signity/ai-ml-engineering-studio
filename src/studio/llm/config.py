"""Per-tenant provider configuration: encrypted credentials, the active choice per feature,
connection tests and the audit trail.

This is the only place a credential is decrypted, and only at the moment a client is built.
Nothing here returns, logs or audits key material; views carry a four-character hint.
"""

import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from studio.auth import Forbidden, Principal
from studio.config import Settings, get_settings
from studio.llm.base import (
    AuthError,
    InvalidResponse,
    LLMClient,
    LLMError,
    ProviderUnavailable,
    Timeout,
)
from studio.llm.crypto import SecretBox, SecretsError, parse_old_keys
from studio.llm.providers import PROVIDERS, build_client, get_provider
from studio.storage.keys import check_id, new_id, validate_tenant_id

FEATURES = ("intent",)
MAX_FALLBACKS = 3
_KEY = re.compile(r"[\x21-\x7e]{16,512}")  # printable ASCII, no spaces or control characters
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}", re.ASCII)
PROBE_SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}
PROBE_MESSAGES = [
    {"role": "system", "content": "You answer with JSON only."},
    {"role": "user", "content": 'Return {"ok": true}.'},
]


class ConfigError(ValueError):
    """A configuration request is not valid. The message is safe to show the caller."""


class NotFound(LookupError):
    """No such credential in this tenant (another tenant's looks the same)."""


class LLMNotConfigured(Exception):
    code = "llm_not_configured"


class LLMCredentialInvalid(Exception):
    code = "llm_credential_invalid"


class SecretsNotConfigured(Exception):
    """STUDIO_SECRETS_KEY is not set, so credentials can be neither stored nor read."""

    code = "secrets_key_not_configured"


@dataclass(frozen=True)
class Target:
    """One provider/model the service may call, and where its credential comes from."""

    provider: str
    model: str
    credential_id: str | None  # None: the operator's platform default
    source: str = "tenant"  # "tenant" | "platform"


@dataclass
class ProbeResult:
    ok: bool
    provider: str
    model: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    error_code: str | None = None
    message: str | None = None
    retry_after: float | None = None
    models_found: int | None = None
    seconds: float = 0.0

    def view(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "provider": self.provider,
            "model": self.model,
            "steps": self.steps,
            "error_code": self.error_code,
            "message": self.message,
            "retry_after": self.retry_after,
            "models_found": self.models_found,
            "seconds": round(self.seconds, 2),
            "note": "A passing test shows the key and model work and can return JSON. "
            "It does not show the answers will be good on your real tasks.",
        }


def check_model(model: str) -> str:
    model = (model or "").strip()
    if not _MODEL.fullmatch(model):
        raise ConfigError("model id must be 1-200 characters: letters, digits and . _ : / @ + -")
    return model


def check_key(api_key: str | None) -> str:
    key = (api_key or "").strip()
    if not _KEY.fullmatch(key):
        raise ConfigError("the API key looks malformed (16-512 printable characters, no spaces)")
    return key


def hint(api_key: str) -> str:
    return api_key[-4:] if api_key else ""


def _iso(value) -> str | None:
    return value.isoformat() if value else None


class LLMConfigManager:
    def __init__(
        self,
        dsn: str,
        settings: Settings | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.dsn = dsn
        self.settings = settings or get_settings()
        self.transport = transport  # tests inject httpx.MockTransport; production leaves None
        self._box: SecretBox | None = None

    # ---- plumbing --------------------------------------------------------------

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    @property
    def secrets_ready(self) -> bool:
        key = self.settings.secrets_key
        return key is not None and bool(key.get_secret_value())

    def box(self) -> SecretBox:
        if self._box is None:
            key = self.settings.secrets_key
            if key is None or not key.get_secret_value():
                raise SecretsNotConfigured("STUDIO_SECRETS_KEY is not set")
            self._box = SecretBox(
                key.get_secret_value(),
                self.settings.secrets_key_version,
                parse_old_keys(self.settings.secrets_old_keys.get_secret_value()),
            )
        return self._box

    def _audit(
        self,
        tenant_id: str,
        actor: str,
        action: str,
        provider: str | None = None,
        model: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO llm_config_audit (tenant_id, actor, action, provider, model, detail) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (tenant_id, actor, action, provider, model, Jsonb(detail or {})),
            )

    def audit(
        self,
        tenant_id: str,
        actor: str,
        action: str,
        provider: str | None = None,
        model: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Public for the service, which records fallback use."""
        self._audit(tenant_id, actor, action, provider, model, detail)

    @staticmethod
    def _need_admin(actor: Principal) -> None:
        if not actor.at_least("admin"):
            raise Forbidden("only an owner or admin can change AI provider settings")

    def _row(self, tenant_id: str, credential_id: str, *, usable: bool = True) -> dict[str, Any]:
        check_id(credential_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM llm_credentials WHERE id = %s AND tenant_id = %s",
                (credential_id, validate_tenant_id(tenant_id)),
            ).fetchone()
        if row is None or (usable and row["status"] == "removed"):
            raise NotFound("credential not found")
        return row

    def _decrypt(self, row: dict[str, Any]) -> str:
        return self.box().decrypt(
            row["ciphertext"], row["nonce"], row["key_version"], row["tenant_id"], row["id"]
        )

    def _client(self, row: dict[str, Any]) -> LLMClient:
        provider = get_provider(row["provider"], ollama_url=self.settings.ollama_url)
        key = self._decrypt(row) if row["ciphertext"] is not None else ""
        return build_client(provider, key, self.transport)

    # ---- views -----------------------------------------------------------------

    def _view(self, row: dict[str, Any], active_for: list[str]) -> dict[str, Any]:
        provider = PROVIDERS.get(row["provider"])
        return {
            "credential_id": row["id"],
            "provider": row["provider"],
            "provider_label": provider.label if provider else row["provider"],
            "label": row["label"],
            "key_hint": row["key_hint"],
            "status": row["status"],
            "last_tested_at": row["last_tested_at"].isoformat() if row["last_tested_at"] else None,
            "last_error_code": row["last_error_code"],
            "created_at": row["created_at"].isoformat(),
            "active_for": active_for,
        }

    def list_credentials(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM llm_credentials WHERE tenant_id = %s AND status <> 'removed' "
                "ORDER BY created_at, id",
                (validate_tenant_id(tenant_id),),
            ).fetchall()
            active = conn.execute(
                "SELECT feature, credential_id, fallbacks FROM llm_active_config "
                "WHERE tenant_id = %s",
                (tenant_id,),
            ).fetchall()
        used: dict[str, set[str]] = {}
        for a in active:
            used.setdefault(a["credential_id"], set()).add(a["feature"])
            for fb in a["fallbacks"]:
                used.setdefault(fb["credential_id"], set()).add(a["feature"])
        return [self._view(r, sorted(used.get(r["id"], ()))) for r in rows]

    def audit_log(self, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, actor, action, provider, model, detail, at FROM llm_config_audit "
                "WHERE tenant_id = %s ORDER BY id DESC LIMIT %s",
                (validate_tenant_id(tenant_id), max(1, min(limit, 500))),
            ).fetchall()
        return [{**r, "at": r["at"].isoformat()} for r in rows]

    # ---- credentials -------------------------------------------------------------

    def create_credential(
        self, actor: Principal, provider: str, api_key: str | None, label: str = ""
    ) -> dict[str, Any]:
        self._need_admin(actor)
        spec = PROVIDERS.get(provider)
        if spec is None:
            raise ConfigError(f"unknown provider; choose one of {sorted(PROVIDERS)}")
        key = check_key(api_key) if spec.needs_key else ""
        label = (label or "").strip()[:100]
        box = self.box()  # fails early, before any row exists, if encryption isn't set up
        cred_id = new_id()
        sealed = box.encrypt(key, actor.tenant_id, cred_id)
        with self._connect() as conn:
            row = conn.execute(
                "INSERT INTO llm_credentials (id, tenant_id, provider, label, ciphertext, nonce, "
                "key_version, key_hint, status, created_by) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'active', %s) RETURNING *",
                (cred_id, actor.tenant_id, provider, label, *sealed, hint(key), actor.email),
            ).fetchone()
        self._audit(actor.tenant_id, actor.email, "created", provider, detail={"label": label})
        return self._view(row, [])

    def rotate_credential(
        self, actor: Principal, credential_id: str, api_key: str
    ) -> dict[str, Any]:
        self._need_admin(actor)
        row = self._row(actor.tenant_id, credential_id)
        if not PROVIDERS[row["provider"]].needs_key:
            raise ConfigError("this provider has no API key to replace")
        key = check_key(api_key)
        sealed = self.box().encrypt(key, actor.tenant_id, row["id"])
        with self._connect() as conn:
            updated = conn.execute(
                "UPDATE llm_credentials SET ciphertext = %s, nonce = %s, key_version = %s, "
                "key_hint = %s, status = 'active', last_error_code = NULL, updated_at = now() "
                "WHERE id = %s AND tenant_id = %s AND status <> 'removed' RETURNING *",
                (*sealed, hint(key), row["id"], actor.tenant_id),
            ).fetchone()
        if updated is None:
            raise NotFound("credential not found")
        self._audit(actor.tenant_id, actor.email, "rotated", row["provider"])
        return self._view(updated, [])

    def remove_credential(self, actor: Principal, credential_id: str) -> dict[str, Any]:
        """Delete the secret (the row stays as a tombstone) and switch off whatever used it."""
        self._need_admin(actor)
        row = self._row(actor.tenant_id, credential_id)
        deactivated: list[str] = []
        with self._connect() as conn, conn.transaction():
            for a in conn.execute(
                "SELECT feature, credential_id, fallbacks FROM llm_active_config "
                "WHERE tenant_id = %s FOR UPDATE",
                (actor.tenant_id,),
            ).fetchall():
                if a["credential_id"] == row["id"]:
                    conn.execute(
                        "DELETE FROM llm_active_config WHERE tenant_id = %s AND feature = %s",
                        (actor.tenant_id, a["feature"]),
                    )
                    deactivated.append(a["feature"])
                elif any(f["credential_id"] == row["id"] for f in a["fallbacks"]):
                    kept = [f for f in a["fallbacks"] if f["credential_id"] != row["id"]]
                    conn.execute(
                        "UPDATE llm_active_config SET fallbacks = %s "
                        "WHERE tenant_id = %s AND feature = %s",
                        (Jsonb(kept), actor.tenant_id, a["feature"]),
                    )
            conn.execute(
                "UPDATE llm_credentials SET ciphertext = NULL, nonce = NULL, key_version = NULL, "
                "key_hint = '', status = 'removed', removed_at = now(), updated_at = now() "
                "WHERE id = %s AND tenant_id = %s",
                (row["id"], actor.tenant_id),
            )
        self._audit(
            actor.tenant_id, actor.email, "removed", row["provider"],
            detail={"deactivated": deactivated},
        )  # fmt: skip
        return {"credential_id": row["id"], "removed": True, "deactivated": deactivated}

    def mark_invalid(self, tenant_id: str, credential_id: str, code: str) -> None:
        """The provider rejected the key at run time. Nothing in progress is touched; callers
        get a clear error until an admin replaces the key."""
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE llm_credentials SET status = 'invalid', last_error_code = %s, "
                "updated_at = now() WHERE id = %s AND tenant_id = %s AND status = 'active' "
                "RETURNING provider",
                (code, credential_id, tenant_id),
            ).fetchone()
        if row:
            self._audit(tenant_id, "system", "invalidated", row["provider"], detail={"code": code})

    # ---- discovery and testing ---------------------------------------------------

    def list_models(self, tenant_id: str, credential_id: str) -> list[str]:
        row = self._row(tenant_id, credential_id)
        try:
            return self._client(row).list_models(self.settings.llm_timeout_seconds)
        except AuthError as exc:
            self.mark_invalid(tenant_id, row["id"], exc.code)
            raise

    def _probe(self, row: dict[str, Any], model: str) -> ProbeResult:
        """Check the key (list models), then the model (a tiny structured call)."""
        result = ProbeResult(False, row["provider"], model)
        started = time.monotonic()
        timeout = self.settings.llm_timeout_seconds
        client = self._client(row)

        def step(name: str, action) -> Any:
            t0 = time.monotonic()
            try:
                value = action()
            except LLMError as exc:
                result.steps.append(
                    {"step": name, "ok": False, "code": exc.code, "seconds": _since(t0)}
                )
                raise
            result.steps.append({"step": name, "ok": True, "seconds": _since(t0)})
            return value

        try:
            try:
                models = step("list_models", lambda: client.list_models(timeout))
                result.models_found = len(models)
            except AuthError:
                raise
            except LLMError:
                pass  # some servers don't list models; the call below still proves the model
            answer = step(
                "structured_output",
                lambda: client.complete_json(PROBE_MESSAGES, PROBE_SCHEMA, model, timeout),
            )
            if not isinstance(answer.get("ok"), bool):
                result.steps[-1].update(ok=False, code=InvalidResponse.code)
                raise InvalidResponse("the model did not follow the requested JSON shape")
            result.ok = True
        except LLMError as exc:
            result.error_code, result.message = exc.code, str(exc)
            result.retry_after = exc.retry_after
        result.seconds = time.monotonic() - started
        return result

    def test(self, actor: Principal, credential_id: str, model: str) -> ProbeResult:
        self._need_admin(actor)
        model = check_model(model)
        row = self._row(actor.tenant_id, credential_id)
        result = self._probe(row, model)
        # What the test proves about the key: rejected -> invalid; accepted (even if the model
        # or a rate limit then failed) -> active; an outage proves nothing, so leave it alone.
        if result.error_code == AuthError.code:
            status = "invalid"
        elif result.error_code in (Timeout.code, ProviderUnavailable.code):
            status = None
        else:
            status = "active"
        with self._connect() as conn:
            conn.execute(
                "UPDATE llm_credentials SET last_tested_at = now(), last_error_code = %s, "
                "status = COALESCE(%s, status), updated_at = now() "
                "WHERE id = %s AND tenant_id = %s AND status <> 'removed'",
                (result.error_code, status, row["id"], actor.tenant_id),
            )
        self._audit(
            actor.tenant_id, actor.email, "tested", row["provider"], model,
            {"ok": result.ok, "error_code": result.error_code},
        )  # fmt: skip
        return result

    # ---- active configuration ----------------------------------------------------

    def activate(
        self,
        actor: Principal,
        feature: str,
        credential_id: str,
        model: str,
        fallbacks: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Make a credential + model the one used for ``feature``. Every choice is tested
        first: an untested model is never activated."""
        self._need_admin(actor)
        if feature not in FEATURES:
            raise ConfigError(f"unknown feature; choose one of {list(FEATURES)}")
        model = check_model(model)
        fallbacks = fallbacks or []
        if len(fallbacks) > MAX_FALLBACKS:
            raise ConfigError(f"at most {MAX_FALLBACKS} fallbacks")
        chain = [{"credential_id": credential_id, "model": model}]
        chain += [
            {"credential_id": f.get("credential_id", ""), "model": check_model(f.get("model", ""))}
            for f in fallbacks
        ]
        seen: set[tuple[str, str]] = set()
        for link in chain:
            pair = (link["credential_id"], link["model"])
            if pair in seen:
                raise ConfigError("the same credential and model appear twice")
            seen.add(pair)
        for i, link in enumerate(chain):
            row = self._row(actor.tenant_id, link["credential_id"])
            if row["status"] != "active":
                raise ConfigError(
                    f"credential '{row['label'] or row['provider']}' is {row['status']}; "
                    "replace its key first"
                )
            result = self.test(actor, row["id"], link["model"])
            if not result.ok:
                where = "the chosen model" if i == 0 else f"fallback {i}"
                raise ConfigError(
                    f"{where} failed its test ({result.error_code}): {result.message}"
                )
        primary = self._row(actor.tenant_id, credential_id)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO llm_active_config (tenant_id, feature, credential_id, model, "
                "fallbacks, updated_by) VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, feature) DO UPDATE SET "
                "credential_id = EXCLUDED.credential_id, "
                "model = EXCLUDED.model, fallbacks = EXCLUDED.fallbacks, "
                "updated_by = EXCLUDED.updated_by, updated_at = now()",
                (actor.tenant_id, feature, primary["id"], model, Jsonb(chain[1:]), actor.email),
            )
        self._audit(
            actor.tenant_id, actor.email, "activated", primary["provider"], model,
            {"feature": feature, "fallbacks": len(chain) - 1},
        )  # fmt: skip
        return self.active(actor.tenant_id)[feature]

    def deactivate(self, actor: Principal, feature: str) -> bool:
        self._need_admin(actor)
        if feature not in FEATURES:
            raise ConfigError(f"unknown feature; choose one of {list(FEATURES)}")
        with self._connect() as conn:
            row = conn.execute(
                "DELETE FROM llm_active_config WHERE tenant_id = %s AND feature = %s "
                "RETURNING credential_id, model",
                (actor.tenant_id, feature),
            ).fetchone()
        if row:
            self._audit(actor.tenant_id, actor.email, "deactivated", detail={"feature": feature})
        return row is not None

    def active(self, tenant_id: str) -> dict[str, Any]:
        """What each feature uses, in a form every member may see: provider, model, status."""
        out: dict[str, Any] = {f: None for f in FEATURES}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT a.feature, a.model, a.fallbacks, a.updated_at, c.provider, c.status "
                "FROM llm_active_config a JOIN llm_credentials c "
                "ON c.id = a.credential_id AND c.tenant_id = a.tenant_id WHERE a.tenant_id = %s",
                (validate_tenant_id(tenant_id),),
            ).fetchall()
        for r in rows:
            out[r["feature"]] = {
                "source": "tenant",
                "provider": r["provider"],
                "model": r["model"],
                "status": r["status"],
                "fallbacks": len(r["fallbacks"]),
                "updated_at": r["updated_at"].isoformat(),
            }
        platform = self._platform_target(tenant_id)
        for feature in FEATURES:
            if out[feature] is None and platform is not None:
                out[feature] = {
                    "source": "platform",
                    "provider": platform.provider,
                    "model": platform.model,
                    "status": "active",
                    "fallbacks": 0,
                    "updated_at": None,
                }
        return out

    # ---- used at run time by LLMService ------------------------------------------

    # ---- the platform's own provider (set by the platform owner) --------------------------

    PLATFORM_SCOPE = ("_platform", "platform")  # what the stored key is bound to (AES-GCM data)

    def platform_row(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute("SELECT * FROM platform_llm_config WHERE id = 1").fetchone()

    def _platform_settings(self) -> tuple[str, str, str] | None:
        """(provider, model, key) of the platform default, or None when there is none. A
        configuration saved by the owner (and switched on) wins over the environment, which
        remains a fallback for deployments that are set up headlessly."""
        row = self.platform_row()
        if row is not None:
            if not row["enabled"]:
                return None
            key = ""
            if row["ciphertext"] is not None:
                key = self.box().decrypt(
                    row["ciphertext"], row["nonce"], row["key_version"], *self.PLATFORM_SCOPE
                )
            return row["provider"], row["model"], key
        s = self.settings
        if not (s.llm_platform_default_enabled and s.llm_platform_default_model):
            return None
        return (
            s.llm_platform_default_provider,
            s.llm_platform_default_model,
            s.llm_platform_default_api_key.get_secret_value(),
        )

    def platform_state(self, tenant_id: str) -> str:
        """ "blocked" (the owner turned the platform provider off for this workspace),
        "available" or "none" (nothing configured)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT platform_ai_allowed FROM tenants WHERE id = %s", (tenant_id,)
            ).fetchone()
        if row is not None and not row["platform_ai_allowed"]:
            return "blocked"
        try:
            return "available" if self._platform_target(tenant_id) else "none"
        except SecretsError:
            return "none"

    def _platform_target(self, tenant_id: str) -> Target | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT platform_ai_allowed FROM tenants WHERE id = %s", (tenant_id,)
            ).fetchone()
        if row is not None and not row["platform_ai_allowed"]:
            return None
        try:
            cfg = self._platform_settings()
        except SecretsError:
            return None
        if cfg is None:
            return None
        provider = PROVIDERS.get(cfg[0])
        if provider is None or (provider.needs_key and not cfg[2]):
            return None
        return Target(provider.id, cfg[1], None, "platform")

    def record_usage(self, tenant_id: str, source: str) -> None:
        """Count one AI call per tenant, day and source (platform key or the tenant's own).
        Counts only: no prompt or answer is kept. A failure here never fails the call."""
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO llm_usage (tenant_id, day, source, calls) "
                    "VALUES (%s, current_date, %s, 1) ON CONFLICT (tenant_id, day, source) "
                    "DO UPDATE SET calls = llm_usage.calls + 1",
                    (tenant_id, source),
                )
        except psycopg.Error:
            pass

    def resolve(self, tenant_id: str, feature: str) -> list[Target]:
        """The ordered providers to try. Raises LLMNotConfigured / LLMCredentialInvalid when
        there is nothing usable, so callers can fall back to the guided form."""
        with self._connect() as conn:
            active = conn.execute(
                "SELECT a.credential_id, a.model, a.fallbacks, c.provider, c.status "
                "FROM llm_active_config a JOIN llm_credentials c "
                "ON c.id = a.credential_id AND c.tenant_id = a.tenant_id "
                "WHERE a.tenant_id = %s AND a.feature = %s",
                (validate_tenant_id(tenant_id), feature),
            ).fetchone()
            if active is None:
                platform = self._platform_target(tenant_id)
                if platform is None:
                    if self.platform_state(tenant_id) == "blocked":
                        raise LLMNotConfigured(
                            "the platform's AI provider is turned off for your workspace; "
                            "add your own AI provider key in Settings"
                        )
                    raise LLMNotConfigured("no AI provider is configured for this workspace")
                return [platform]
            if active["status"] != "active":
                raise LLMCredentialInvalid("the configured AI provider key is not valid")
            chain = [Target(active["provider"], active["model"], active["credential_id"])]
            for fb in active["fallbacks"]:
                row = conn.execute(
                    "SELECT provider, status FROM llm_credentials WHERE id = %s AND tenant_id = %s",
                    (fb["credential_id"], tenant_id),
                ).fetchone()
                if row and row["status"] == "active":
                    chain.append(Target(row["provider"], fb["model"], fb["credential_id"]))
        return chain

    def client_for(self, tenant_id: str, target: Target) -> LLMClient:
        if target.credential_id is None:  # the platform's provider
            provider = get_provider(target.provider, ollama_url=self.settings.ollama_url)
            cfg = self._platform_settings()
            return build_client(provider, cfg[2] if cfg else "", self.transport)
        return self._client(self._row(tenant_id, target.credential_id))

    # ---- platform owner: the platform provider ---------------------------------------------

    def platform_view(self) -> dict[str, Any]:
        row = self.platform_row()
        env = self.settings
        view: dict[str, Any] = {
            "configured": row is not None,
            "source": "console" if row else ("environment" if env.llm_platform_default_enabled
                                              and env.llm_platform_default_model else None),
            "secrets_ready": self.secrets_ready,
        }  # fmt: skip
        if row:
            view |= {
                "provider": row["provider"],
                "model": row["model"],
                "key_hint": row["key_hint"],
                "enabled": row["enabled"],
                "last_test_ok": row["last_test_ok"],
                "last_tested_at": _iso(row["last_tested_at"]),
                "updated_by": row["updated_by"],
                "updated_at": row["updated_at"].isoformat(),
            }  # fmt: skip
        return view

    def set_platform_config(
        self, actor_email: str, provider: str, model: str, api_key: str | None
    ) -> dict[str, Any]:
        """Save the platform provider. It is switched off and untested until the owner runs
        the test and then turns it on, so a typo can't start sending schema information to a
        provider nobody checked. Leaving the key out keeps the saved key (same provider only)."""
        spec = PROVIDERS.get(provider)
        if spec is None:
            raise ConfigError(f"unknown provider; choose one of {sorted(PROVIDERS)}")
        model = check_model(model)
        box = self.box()
        old = self.platform_row()
        if spec.needs_key:
            if api_key:
                sealed, hint_ = (
                    box.encrypt(check_key(api_key), *self.PLATFORM_SCOPE),
                    hint(api_key.strip()),
                )
            elif old and old["provider"] == provider and old["ciphertext"] is not None:
                sealed = (old["ciphertext"], old["nonce"], old["key_version"])
                hint_ = old["key_hint"]
            else:
                raise ConfigError("this provider needs an API key")
        else:
            sealed, hint_ = (None, None, None), ""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO platform_llm_config (id, provider, model, ciphertext, nonce, "
                "key_version, key_hint, enabled, last_test_ok, last_tested_at, updated_by) "
                "VALUES (1, %s, %s, %s, %s, %s, %s, false, NULL, NULL, %s) "
                "ON CONFLICT (id) DO UPDATE SET provider = EXCLUDED.provider, model = "
                "EXCLUDED.model, ciphertext = EXCLUDED.ciphertext, nonce = EXCLUDED.nonce, "
                "key_version = EXCLUDED.key_version, key_hint = EXCLUDED.key_hint, "
                "enabled = false, last_test_ok = NULL, last_tested_at = NULL, "
                "updated_at = now(), updated_by = EXCLUDED.updated_by",
                (provider, model, *sealed, hint_, actor_email),
            )
        return self.platform_view()

    def test_platform_config(self) -> ProbeResult:
        row = self.platform_row()
        if row is None:
            raise ConfigError("save the platform provider first")
        result = self._probe(
            {**row, "tenant_id": self.PLATFORM_SCOPE[0], "id": self.PLATFORM_SCOPE[1]},
            row["model"],
        )
        with self._connect() as conn:
            conn.execute(
                "UPDATE platform_llm_config SET last_test_ok = %s, last_tested_at = now() "
                "WHERE id = 1",
                (result.ok,),
            )
        return result

    def set_platform_enabled(self, enabled: bool) -> dict[str, Any]:
        row = self.platform_row()
        if row is None:
            raise ConfigError("save the platform provider first")
        if enabled and not row["last_test_ok"]:
            raise ConfigError("run the test and get a pass before turning this on")
        with self._connect() as conn:
            conn.execute("UPDATE platform_llm_config SET enabled = %s WHERE id = 1", (enabled,))
        return self.platform_view()

    # ---- operator -----------------------------------------------------------------

    def reencrypt_all(self) -> int:
        """Move every credential to the current master key. Returns how many rows changed."""
        box, changed = self.box(), 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM llm_credentials WHERE ciphertext IS NOT NULL AND key_version <> %s",
                (box.current_version,),
            ).fetchall()
            for r in rows:
                plain = self._decrypt(r)
                sealed = box.encrypt(plain, r["tenant_id"], r["id"])
                rows_updated = conn.execute(
                    "UPDATE llm_credentials SET ciphertext = %s, nonce = %s, key_version = %s "
                    "WHERE id = %s AND tenant_id = %s AND ciphertext = %s",
                    (*sealed, r["id"], r["tenant_id"], r["ciphertext"]),
                ).rowcount  # 0 when the key was rotated meanwhile: keep the newer one
                changed += rows_updated
        return changed


def _since(t0: float) -> float:
    return round(time.monotonic() - t0, 2)


__all__ = [
    "FEATURES",
    "ConfigError",
    "LLMConfigManager",
    "LLMCredentialInvalid",
    "LLMNotConfigured",
    "NotFound",
    "SecretsError",
    "SecretsNotConfigured",
    "Target",
    "ProbeResult",
]
