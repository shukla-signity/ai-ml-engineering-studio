"""API. Training is a background job: POST /models/train returns 202 and a job id,
a worker process does the training, and clients poll GET /jobs/{id}.

Storage: every dataset and model artifact is an object under
``tenants/<tenant>/...``, recorded with its SHA-256 and verified on every read.

Authentication: every endpoint except /health and the sign-in endpoints (/auth/login and the
invite links) needs either ``Authorization: Bearer <api key>`` or the session cookie that
/auth/login sets (state-changing requests with the cookie must also send its token in
``X-CSRF-Token``). Either way it identifies a user and therefore exactly one tenant; the
tenant is never taken from the request body, URL or headers. A resource that belongs to
another tenant is indistinguishable from one that doesn't exist (404).

Known shortcut, replaced in a later phase:
artifacts are hash-checked but not yet signed (Phase 6).
"""

import hashlib
import io
import json
import logging
import math
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psycopg
from fastapi import Depends, FastAPI, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

import studio
from studio.api.limits import BodyLimitMiddleware
from studio.append import AppendRejected, combine
from studio.auth import AuthError, AuthRepo, Forbidden, Principal, Role
from studio.config import get_settings
from studio.datasets import (
    DatasetError,
    DatasetRepo,
    ingest_csv,
    parse_csv,
    profile_frame,
    read_dataset_frame,
    safe_name,
)
from studio.experiments import ExperimentRepo
from studio.intent.engine import MAX_ROUNDS, final_spec
from studio.intent.repo import IntentRepo
from studio.intent.schema import MAX_QUESTIONS, AnswerIn, IntentProposal
from studio.llm import redact
from studio.llm.base import LLMError
from studio.llm.config import (
    ConfigError,
    LLMConfigManager,
    LLMCredentialInvalid,
    LLMNotConfigured,
    NotFound,
    SecretsNotConfigured,
)
from studio.llm.crypto import SecretsError
from studio.llm.providers import PROVIDERS
from studio.login import LoginFailed, LoginRepo, TooManyAttempts, constant_time_equals
from studio.ml.explain import explain as explain_rows
from studio.ml.reference import input_warnings
from studio.ml.retrain import decide, spec_time_column, time_extent
from studio.ml.taskspec import TaskSpec, validate_task_spec
from studio.ml.train import Task
from studio.ml.uncertainty import apply_calibration, apply_forecast_interval, apply_interval
from studio.monitoring import MonitoringRepo
from studio.platform import Conflict, PlatformPrincipal, PlatformRepo
from studio.storage.base import IntegrityError, ObjectNotFound
from studio.storage.keys import InvalidIdError, check_id, new_id, tenant_key, tenant_of
from studio.storage.local import LocalBackend
from studio.storage.objects import ObjectStore
from studio.storage.registry import ObjectRegistry
from studio.versions import (
    ID_RE,
    ModelVersionRepo,
    VersionConflict,
    VersionNotFound,
    default_model_name,
    task_family,
    valid_model_name,
)
from studio.worker.queue import Queue

log = logging.getLogger("studio.api")

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PREDICT_ROWS = 1000


class NewUserRequest(BaseModel):
    email: str = Field(max_length=254)
    role: Role = "member"


class LoginRequest(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=1000)


class AcceptInviteRequest(BaseModel):
    token: str = Field(max_length=100)
    password: str = Field(max_length=1000)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(max_length=1000)
    new_password: str = Field(max_length=1000)


class PlatformLoginRequest(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=1000)
    code: str = Field(max_length=20)  # authenticator code, or a recovery code


class SetupStartRequest(BaseModel):
    token: str = Field(max_length=100)
    password: str = Field(max_length=1000)


class SetupConfirmRequest(BaseModel):
    token: str = Field(max_length=100)
    code: str = Field(max_length=20)


class NewCompanyRequest(BaseModel):
    id: str = Field(max_length=63)
    name: str = Field(default="", max_length=200)
    owner_email: str = Field(max_length=254)
    max_concurrent_jobs: int | None = Field(default=None, ge=1, le=1000)
    max_queued_jobs: int | None = Field(default=None, ge=1, le=100000)
    max_storage_bytes: int | None = Field(default=None, ge=1, le=10**15)


class PatchCompanyRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    max_concurrent_jobs: int | None = Field(default=None, ge=1, le=1000)
    max_queued_jobs: int | None = Field(default=None, ge=1, le=100000)
    max_storage_bytes: int | None = Field(default=None, ge=1, le=10**15)


class CompanyAIRequest(BaseModel):
    platform_key_allowed: bool


class OwnerInviteRequest(BaseModel):
    email: str = Field(max_length=254)


class PlatformProviderRequest(BaseModel):
    provider: str = Field(max_length=40)
    model: str = Field(min_length=1, max_length=200)
    api_key: SecretStr | None = Field(default=None, max_length=600)


class EnabledRequest(BaseModel):
    enabled: bool


class NewKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)


class TrainRequest(BaseModel):
    """Exactly one of: a confirmed ``intent_id``, a full ``task_spec``, or the older
    ``target`` + ``task``. ``dataset_id`` is needed for the last two; an intent knows its own."""

    dataset_id: str | None = None
    target: str | None = None
    task: Task | None = None
    task_spec: TaskSpec | None = None
    intent_id: str | None = Field(default=None, max_length=40)
    # Which model this trains a new version of. Leave it out for "<target>-<kind of task>".
    model_name: str | None = Field(default=None, max_length=63)

    @field_validator("model_name")
    @classmethod
    def _name(cls, v: str | None) -> str | None:
        if v is not None and not valid_model_name(v):
            raise ValueError(
                "model_name: lowercase letters, digits, '.', '_' or '-', starting with a letter "
                "or digit, at most 63 characters, and not a 32-character hex id"
            )
        return v

    @model_validator(mode="after")
    def _one_form(self):
        legacy = self.target is not None or self.task is not None
        if sum([self.intent_id is not None, self.task_spec is not None, legacy]) != 1:
            raise ValueError("give exactly one of: intent_id, task_spec, or target and task")
        if legacy and (self.target is None or self.task is None):
            raise ValueError("give both target and task")
        if self.intent_id is None and self.dataset_id is None:
            raise ValueError("dataset_id is required unless an intent_id is given")
        return self


class IntentRequest(BaseModel):
    text: str = Field(min_length=3, max_length=2000)

    @field_validator("text", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v


class AnswersRequest(BaseModel):
    answers: list[AnswerIn] = Field(min_length=1, max_length=MAX_QUESTIONS)


class IntentConflict(Exception):
    """The intent is not in a state that allows this. ``code`` tells the UI which."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class NewCredentialRequest(BaseModel):
    provider: str = Field(max_length=40)
    api_key: SecretStr | None = Field(default=None, max_length=600)  # not needed for Ollama
    label: str = Field(default="", max_length=100)


class RotateCredentialRequest(BaseModel):
    api_key: SecretStr = Field(max_length=600)


class TestConnectionRequest(BaseModel):
    model: str = Field(min_length=1, max_length=200)


class FallbackRequest(BaseModel):
    credential_id: str = Field(max_length=64)
    model: str = Field(min_length=1, max_length=200)


class ActivateRequest(BaseModel):
    credential_id: str = Field(max_length=64)
    model: str = Field(min_length=1, max_length=200)
    fallbacks: list[FallbackRequest] = Field(default_factory=list, max_length=3)


class AnalyzeRequest(BaseModel):
    """Which goal to judge the dataset against. Leave both out for the dataset-only report."""

    target: str | None = None
    task: Task | None = None

    @model_validator(mode="after")
    def _both_or_neither(self):
        if (self.target is None) != (self.task is None):
            raise ValueError("give both target and task, or neither")
        return self


class PromoteRequest(BaseModel):
    force: bool = False  # admins only: override the champion comparison (never the gate)
    reason: str | None = Field(default=None, max_length=500)


class RollbackRequest(BaseModel):
    to_version: int | None = Field(default=None, ge=1)  # default: the one it replaced
    reason: str | None = Field(default=None, max_length=500)


class RetrainRequest(BaseModel):
    dataset_id: str | None = None  # default: the newest dataset grown from the current one
    force: bool = False  # train even when no trigger fired


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_PREDICT_ROWS)
    explain: bool = False  # add the top contributing columns for each row (at most 100 rows)
    top_k: int = Field(default=5, ge=1, le=20)


class ActualItem(BaseModel):
    prediction_id: int = Field(gt=0)
    actual: str | int | float | bool


class ActualsRequest(BaseModel):
    actuals: list[ActualItem] = Field(min_length=1, max_length=MAX_PREDICT_ROWS)


def _job_view(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["id"],
        "task": job["task_name"],
        "status": job["status"],
        "attempts": job["attempts"],
        "max_attempts": job["max_attempts"],
        "progress": job["progress"] or 0,
        "message": job["message"],
        "error": job["error"],
        "cancel_requested": job["cancel_requested"],
        "model_id": job["payload"].get("model_id"),
    }


def _dataset_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_id": row["id"],
        "name": row["name"],
        "rows": row["row_count"],
        "sha256": row["sha256"],
        "columns": row["profile"]["columns"],
        "warnings": row["profile"]["warnings"],
        "version": row.get("version", 1),
        "parent_id": row.get("parent_id"),
        "append": row.get("append_info"),
    }


def _quality_payload(dataset_id: str, target: str | None, task: str | None) -> dict[str, Any]:
    return {"dataset_id": dataset_id, "target": target, "task": task}


LLM_STATUS = {
    "provider_auth": 400,
    "model_not_found": 400,
    "invalid_response": 502,
    "bad_request": 400,
    "rate_limited": 429,
    "timeout": 504,
    "provider_unavailable": 502,
}


def create_app(
    storage_dir: str | Path | None = None,
    database_url: str | None = None,
    llm_transport: Any = None,
) -> FastAPI:
    """``llm_transport`` lets tests replace the network used to reach AI providers."""
    redact.install()
    settings = get_settings()
    dsn = database_url or settings.database_url
    app = FastAPI(title="AI/ML Engineering Studio", version=studio.__version__)
    app.add_middleware(BodyLimitMiddleware, file_limit=MAX_UPLOAD_BYTES)
    store = ObjectStore(LocalBackend(storage_dir or settings.storage_dir), ObjectRegistry(dsn))
    datasets = DatasetRepo(dsn)
    experiments = ExperimentRepo(dsn)
    versions = ModelVersionRepo(dsn)
    monitoring = MonitoringRepo(dsn)
    intents = IntentRepo(dsn)
    queue = Queue(dsn)
    auth = AuthRepo(dsn)
    logins = LoginRepo(dsn, settings)
    llm = LLMConfigManager(dsn, settings, llm_transport)
    platform = PlatformRepo(dsn, settings, llm, logins)

    def current_principal(
        request: Request, authorization: str | None = Header(default=None)
    ) -> Principal:
        """Authenticate the request by API key or by session cookie. Every failure is the
        same 401, so a caller can't tell a wrong key from a revoked, expired or disabled one.
        A key in the Authorization header is used if there is one; it needs no CSRF token,
        because a browser never adds it by itself. A cookie is added by the browser to
        requests any site can trigger, so changes made with one must echo its CSRF token."""
        if authorization:
            scheme, _, token = authorization.partition(" ")
            principal = auth.authenticate(token.strip()) if scheme.lower() == "bearer" else None
        else:
            principal = logins.authenticate_session(
                request.cookies.get(settings.session_cookie_name, "")
            )
            if principal and request.method not in ("GET", "HEAD", "OPTIONS"):
                sent = request.headers.get("x-csrf-token", "")
                if not sent or not constant_time_equals(sent, principal.csrf_token or ""):
                    raise HTTPException(403, "missing or invalid CSRF token")
        if principal is None:
            raise HTTPException(
                401, "missing or invalid credentials", headers={"WWW-Authenticate": "Bearer"}
            )
        if principal.suspended and request.url.path not in ("/me", "/auth/logout"):
            raise HTTPException(403, "this workspace is suspended; contact the platform owner")
        return principal

    def client_ip(request: Request) -> str:
        if settings.trust_forwarded_for:
            forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
            if forwarded:
                return forwarded[:64]
        return request.client.host if request.client else "unknown"

    def set_session_cookie(response: Response, session) -> None:
        response.set_cookie(
            settings.session_cookie_name,
            session.token,
            max_age=session.max_age_s,
            httponly=True,
            secure=settings.cookie_secure,
            samesite="lax",
            path=settings.session_cookie_path,
        )

    def session_view(p: Principal) -> dict[str, Any]:
        return {
            "tenant": p.tenant_id,
            "user_id": p.user_id,
            "email": p.email,
            "role": p.role,
            "csrf_token": p.csrf_token,
        }

    def enforce_quota(tenant: str, incoming: int) -> None:
        """Only uploads and appends are refused: a worker's own writes never are, so a job
        never fails halfway because the workspace filled up."""
        used, limit = auth.storage(tenant)
        if limit is not None and used + incoming > limit:
            raise HTTPException(
                413,
                f"this workspace's storage quota is full ({used / 1e6:.1f} of "
                f"{limit / 1e6:.1f} MB used). Remove data or ask the platform owner for more.",
            )

    def get_tenant(principal: Principal = Depends(current_principal)) -> str:
        return principal.tenant_id

    def require_admin(principal: Principal = Depends(current_principal)) -> Principal:
        if not principal.at_least("admin"):
            raise HTTPException(403, "this needs the admin or owner role")
        return principal

    @app.exception_handler(Conflict)
    def _conflict(_, exc: Conflict):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(AuthError)
    def _auth_error(_, exc: AuthError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(Forbidden)
    def _forbidden(_, exc: Forbidden):
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    def _invalid_request(_, exc: RequestValidationError):
        # FastAPI's default echoes each offending value back, which would put a pasted API key
        # into a 422 body (and from there into logs). Keep where and why, drop the value.
        errors = [{k: v for k, v in e.items() if k not in ("input", "ctx", "url")}
                  for e in exc.errors()]  # fmt: skip
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    @app.exception_handler(ObjectNotFound)
    def _missing_object(_, exc: ObjectNotFound):
        log.error("stored object missing: %s", exc)
        return JSONResponse(
            status_code=409,
            content={"detail": "a stored file for this resource is missing", "code": "missing"},
        )

    @app.exception_handler(ConfigError)
    def _config_error(_, exc: ConfigError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(NotFound)
    def _llm_not_found(_, exc: NotFound):
        return JSONResponse(status_code=404, content={"detail": "not found"})

    @app.exception_handler(SecretsNotConfigured)
    def _no_secrets_key(_, exc: SecretsNotConfigured):
        return JSONResponse(
            status_code=503,
            content={
                "detail": "AI provider settings are unavailable: the server has no "
                "STUDIO_SECRETS_KEY. Ask the operator to set one.",
                "code": exc.code,
            },
        )

    @app.exception_handler(SecretsError)
    def _secrets_error(_, exc: SecretsError):
        log.error("secrets error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "a stored credential could not be decrypted", "code": "decrypt"},
        )

    @app.exception_handler(IntentConflict)
    def _intent_conflict(_, exc: IntentConflict):
        return JSONResponse(status_code=409, content={"detail": str(exc), "code": exc.code})

    @app.exception_handler(AppendRejected)
    def _append_rejected(_, exc: AppendRejected):
        status = 409 if exc.code == "nothing_to_append" else 422
        body = {"detail": str(exc), "code": exc.code, **exc.details}
        return JSONResponse(status_code=status, content=body)

    @app.exception_handler(VersionNotFound)
    def _version_not_found(_, exc: VersionNotFound):
        return JSONResponse(status_code=404, content={"detail": "model version not found"})

    @app.exception_handler(VersionConflict)
    def _version_conflict(_, exc: VersionConflict):
        return JSONResponse(
            status_code=409,
            content={"detail": str(exc), "code": exc.code, "forceable": exc.forceable},
        )

    @app.exception_handler(LLMNotConfigured)
    @app.exception_handler(LLMCredentialInvalid)
    def _llm_unavailable(_, exc: LLMNotConfigured | LLMCredentialInvalid):
        return JSONResponse(status_code=409, content={"detail": str(exc), "code": exc.code})

    @app.exception_handler(LLMError)
    def _llm_error(_, exc: LLMError):
        headers = {"Retry-After": str(int(exc.retry_after))} if exc.retry_after else None
        return JSONResponse(
            status_code=LLM_STATUS.get(exc.code, 502),
            content={"detail": str(exc), "code": exc.code},
            headers=headers,
        )

    @app.exception_handler(InvalidIdError)
    def _bad_id(_, exc: InvalidIdError):
        return JSONResponse(status_code=404, content={"detail": "not found"})

    @app.exception_handler(IntegrityError)
    def _integrity(_, exc: IntegrityError):
        # Stored bytes no longer match what we recorded. Never load them; say nothing useful
        # to the client beyond the fact, and leave the detail in the server log.
        log.error("integrity failure: %s", exc)
        return JSONResponse(
            status_code=500, content={"detail": "stored data failed integrity verification"}
        )

    def trained_model(model_id: str, tenant: str) -> tuple[dict[str, Any], str]:
        """Resolve a model through the database: the job that finished it says where its
        files are. Returns (metadata, storage prefix). Other tenants' models do not exist."""
        check_id(model_id)
        job = queue.find_train_job(model_id, tenant)
        if job is None:
            raise HTTPException(404, "model not found")
        if job["status"] != "done":
            raise HTTPException(404, f"model not ready: job {job['id']} is {job['status']}")
        prefix = job["output_key"]
        if tenant_of(prefix) != tenant:  # defence in depth: the recorded key must be ours
            raise HTTPException(404, "model not found")
        meta = json.loads(store.get(f"{prefix}/meta.json"))
        return {"model_id": model_id, "job_id": job["id"], **meta}, prefix

    @app.get("/health")
    def health():
        return {"status": "ok", "version": studio.__version__}

    # ---- who am I, users, API keys ---------------------------------------

    def _user_view(u: dict[str, Any]) -> dict[str, Any]:
        return {
            "user_id": u["id"],
            "email": u["email"],
            "role": u["role"],
            "disabled": u["disabled_at"] is not None,
        }

    def _key_view(k: dict[str, Any]) -> dict[str, Any]:
        return {
            "key_id": k["id"],
            "user_id": k["user_id"],
            "email": k["email"],
            "name": k["name"],
            "created_at": k["created_at"].isoformat(),
            "last_used_at": k["last_used_at"].isoformat() if k["last_used_at"] else None,
            "expires_at": k["expires_at"].isoformat() if k["expires_at"] else None,
            "revoked": k["revoked_at"] is not None,
        }

    @app.get("/me")
    def me(p: Principal = Depends(current_principal)):
        view = {
            "tenant": p.tenant_id,
            "user_id": p.user_id,
            "email": p.email,
            "role": p.role,
            "suspended": p.suspended,
        }
        # A signed-in browser needs the token to send with its changes; a key holder has none.
        return (
            {**view, "auth": "session", "csrf_token": p.csrf_token}
            if p.session_id
            else {**view, "auth": "api_key"}
        )

    # ---- sign in ----------------------------------------------------------

    @app.post("/auth/login")
    def login(req: LoginRequest, request: Request, response: Response):
        try:
            session = logins.login(
                req.email, req.password, client_ip(request), request.headers.get("user-agent")
            )
        except LoginFailed:
            raise HTTPException(401, "wrong email or password") from None
        except TooManyAttempts as exc:
            raise HTTPException(
                429, str(exc), headers={"Retry-After": str(exc.retry_after_s)}
            ) from None
        set_session_cookie(response, session)
        return session_view(session.principal)

    @app.post("/auth/logout")
    def logout(request: Request, response: Response, p: Principal = Depends(current_principal)):
        logins.logout(p, client_ip(request))
        response.delete_cookie(settings.session_cookie_name, path=settings.session_cookie_path)
        return {"signed_out": True}

    @app.get("/auth/invites/{token}")
    def invite_info(token: str):
        info = logins.invite_info(token)
        if info is None:
            raise HTTPException(404, "this invite link is not valid or has expired")
        return {**info, "expires_at": info["expires_at"].isoformat()}

    @app.post("/auth/invites/accept")
    def accept_invite(req: AcceptInviteRequest, request: Request, response: Response):
        session = logins.accept_invite(
            req.token, req.password, client_ip(request), request.headers.get("user-agent")
        )
        set_session_cookie(response, session)
        return session_view(session.principal)

    @app.post("/auth/password")
    def change_password(
        req: ChangePasswordRequest, request: Request, p: Principal = Depends(current_principal)
    ):
        logins.change_password(p, req.current_password, req.new_password, client_ip(request))
        return {"changed": True}

    def _invite_view(i: dict[str, Any]) -> dict[str, Any]:
        return {
            "invite_id": i["id"],
            "email": i["email"],
            "role": i["role"],
            "resets_password": bool(i.get("resets_password", i.get("user_id"))),
            "created_at": i["created_at"].isoformat(),
            "expires_at": i["expires_at"].isoformat(),
        }

    @app.get("/invites")
    def list_invites(p: Principal = Depends(require_admin)):
        return [_invite_view(i) for i in logins.list_invites(p.tenant_id)]

    @app.post("/invites", status_code=201)
    def add_invite(req: NewUserRequest, request: Request, p: Principal = Depends(require_admin)):
        invite, token = logins.create_invite(
            p.tenant_id, req.email, req.role, p, ip=client_ip(request)
        )
        # The only time this link is ever shown.
        return {**_invite_view(invite), "link": logins.link(token), "token": token}

    @app.delete("/invites/{invite_id}")
    def cancel_invite(invite_id: str, request: Request, p: Principal = Depends(require_admin)):
        if not logins.revoke_invite(p, invite_id, client_ip(request)):
            raise HTTPException(404, "invite not found")
        return {"invite_id": invite_id, "revoked": True}

    @app.get("/audit")
    def audit_log(limit: int = 100, p: Principal = Depends(require_admin)):
        return [{**e, "at": e["at"].isoformat()} for e in logins.audit_log(p.tenant_id, limit)]

    @app.get("/users")
    def list_users(p: Principal = Depends(require_admin)):
        return [_user_view(u) for u in auth.list_users(p.tenant_id)]

    @app.post("/users", status_code=201)
    def add_user(req: NewUserRequest, p: Principal = Depends(require_admin)):
        user, key = auth.create_user(p, req.email, req.role)
        # The only time this key is ever shown.
        return {**_user_view(user), "api_key": key.plaintext, "key_id": key.key_id}

    @app.delete("/users/{user_id}")
    def remove_user(user_id: str, p: Principal = Depends(require_admin)):
        if not auth.disable_user(p, user_id):
            raise HTTPException(404, "user not found")
        return {"user_id": user_id, "disabled": True}

    @app.get("/keys")
    def list_keys(p: Principal = Depends(current_principal)):
        return [_key_view(k) for k in auth.list_keys(p)]

    @app.post("/keys", status_code=201)
    def add_key(req: NewKeyRequest, p: Principal = Depends(current_principal)):
        key = auth.create_key(p, req.name, req.expires_in_days)
        return {"key_id": key.key_id, "api_key": key.plaintext}  # shown once

    @app.delete("/keys/{key_id}")
    def revoke_key(key_id: str, p: Principal = Depends(current_principal)):
        if not auth.revoke_key(p, key_id):
            raise HTTPException(404, "key not found")
        return {"key_id": key_id, "revoked": True}

    # ---- platform owner console ----------------------------------------------
    # Separate from everything above: these routes accept only a platform session cookie (never
    # an API key or a company user's session), and the company routes reject platform sessions.
    # They return settings and counts, never a company's data.

    def platform_principal(request: Request) -> PlatformPrincipal:
        p = None
        if not request.headers.get("authorization"):
            p = platform.authenticate_session(request.cookies.get(settings.session_cookie_name, ""))
            if p and request.method not in ("GET", "HEAD", "OPTIONS"):
                sent = request.headers.get("x-csrf-token", "")
                if not sent or not constant_time_equals(sent, p.csrf_token):
                    raise HTTPException(403, "missing or invalid CSRF token")
        if p is None:
            raise HTTPException(401, "missing or invalid credentials")
        return p

    def found(fn, *args):
        try:
            return fn(*args)
        except LookupError:
            raise HTTPException(404, "company not found") from None

    def platform_session_view(p: PlatformPrincipal) -> dict[str, Any]:
        return {"admin_id": p.admin_id, "email": p.email, "csrf_token": p.csrf_token}

    @app.post("/platform/auth/setup/start")
    def platform_setup_start(req: SetupStartRequest):
        return platform.setup_start(req.token, req.password)

    @app.post("/platform/auth/setup/confirm")
    def platform_setup_confirm(req: SetupConfirmRequest, request: Request, response: Response):
        session, codes = platform.setup_confirm(
            req.token, req.code, client_ip(request), request.headers.get("user-agent")
        )
        set_session_cookie(response, session)
        return {
            **platform_session_view(session.principal),
            "recovery_codes": codes,
            "note": "Each recovery code works once. Store them somewhere safe: they are not "
            "shown again.",
        }

    @app.post("/platform/auth/login")
    def platform_login(req: PlatformLoginRequest, request: Request, response: Response):
        try:
            session = platform.login(
                req.email, req.password, req.code, client_ip(request),
                request.headers.get("user-agent"),
            )  # fmt: skip
        except LoginFailed:
            raise HTTPException(401, "wrong email, password or code") from None
        except TooManyAttempts as exc:
            raise HTTPException(
                429, str(exc), headers={"Retry-After": str(exc.retry_after_s)}
            ) from None
        set_session_cookie(response, session)
        return platform_session_view(session.principal)

    @app.post("/platform/auth/logout")
    def platform_logout(
        request: Request, response: Response, p: PlatformPrincipal = Depends(platform_principal)
    ):
        platform.logout(p, client_ip(request))
        response.delete_cookie(settings.session_cookie_name, path=settings.session_cookie_path)
        return {"signed_out": True}

    @app.get("/platform/me")
    def platform_me(p: PlatformPrincipal = Depends(platform_principal)):
        return platform_session_view(p)

    @app.get("/platform/companies")
    def platform_companies(_: PlatformPrincipal = Depends(platform_principal)):
        return {"companies": platform.companies()}

    @app.post("/platform/companies", status_code=201)
    def platform_add_company(
        req: NewCompanyRequest, request: Request, p: PlatformPrincipal = Depends(platform_principal)
    ):
        company, token = platform.create_company(
            p.email,
            req.id,
            req.name or req.id,
            req.owner_email,
            {
                "max_concurrent_jobs": req.max_concurrent_jobs
                or settings.tenant_max_concurrent_jobs,
                "max_queued_jobs": req.max_queued_jobs or settings.tenant_max_queued_jobs,
                "max_storage_bytes": req.max_storage_bytes,
            },
            client_ip(request),
        )
        # The only time this link is ever shown.
        return {"company": company, "invite_link": logins.link(token)}

    @app.get("/platform/companies/{tenant_id}/usage")
    def platform_company_usage(tenant_id: str, _: PlatformPrincipal = Depends(platform_principal)):
        usage = platform.usage(tenant_id)
        if usage is None:
            raise HTTPException(404, "company not found")
        return usage

    @app.patch("/platform/companies/{tenant_id}")
    def platform_patch_company(
        tenant_id: str,
        req: PatchCompanyRequest,
        request: Request,
        p: PlatformPrincipal = Depends(platform_principal),
    ):
        changes = req.model_dump(exclude_unset=True)
        if changes.get("name", "x") is None:
            changes.pop("name")
        return found(platform.update_company, p.email, tenant_id, changes, client_ip(request))

    @app.post("/platform/companies/{tenant_id}/suspend")
    def platform_suspend(
        tenant_id: str, request: Request, p: PlatformPrincipal = Depends(platform_principal)
    ):
        return found(platform.suspend, p.email, tenant_id, client_ip(request))

    @app.post("/platform/companies/{tenant_id}/reactivate")
    def platform_reactivate(
        tenant_id: str, request: Request, p: PlatformPrincipal = Depends(platform_principal)
    ):
        return found(platform.reactivate, p.email, tenant_id, client_ip(request))

    @app.post("/platform/companies/{tenant_id}/owner-invite", status_code=201)
    def platform_owner_invite(
        tenant_id: str,
        req: OwnerInviteRequest,
        request: Request,
        p: PlatformPrincipal = Depends(platform_principal),
    ):
        _, token = found(platform.owner_invite, p.email, tenant_id, req.email, client_ip(request))
        return {"invite_link": logins.link(token)}

    @app.patch("/platform/companies/{tenant_id}/ai")
    def platform_company_ai(
        tenant_id: str,
        req: CompanyAIRequest,
        request: Request,
        p: PlatformPrincipal = Depends(platform_principal),
    ):
        return found(
            platform.set_platform_ai_allowed,
            p.email,
            tenant_id,
            req.platform_key_allowed,
            client_ip(request),
        )

    @app.get("/platform/ai-provider")
    def platform_ai_provider(_: PlatformPrincipal = Depends(platform_principal)):
        return {**llm.platform_view(), "providers": llm_providers(None)["providers"]}

    @app.put("/platform/ai-provider")
    def platform_set_ai_provider(
        req: PlatformProviderRequest,
        request: Request,
        p: PlatformPrincipal = Depends(platform_principal),
    ):
        view = llm.set_platform_config(
            p.email,
            req.provider,
            req.model,
            req.api_key.get_secret_value() if req.api_key else None,
        )
        with platform._connect() as conn:
            platform.audit(
                conn, p.email, "ai_provider.saved", None,
                {"provider": req.provider, "model": req.model}, client_ip(request),
            )  # fmt: skip
        return view

    @app.post("/platform/ai-provider/test")
    def platform_test_ai_provider(
        request: Request, p: PlatformPrincipal = Depends(platform_principal)
    ):
        result = llm.test_platform_config()
        with platform._connect() as conn:
            platform.audit(
                conn, p.email, "ai_provider.tested", None, {"ok": result.ok}, client_ip(request)
            )
        return result.view()

    @app.post("/platform/ai-provider/enabled")
    def platform_enable_ai_provider(
        req: EnabledRequest, request: Request, p: PlatformPrincipal = Depends(platform_principal)
    ):
        view = llm.set_platform_enabled(req.enabled)
        with platform._connect() as conn:
            platform.audit(
                conn, p.email, "ai_provider.enabled" if req.enabled else "ai_provider.disabled",
                None, {}, client_ip(request),
            )  # fmt: skip
        return view

    @app.get("/platform/audit")
    def platform_audit(limit: int = 200, _: PlatformPrincipal = Depends(platform_principal)):
        return {"entries": platform.audit_log(limit)}

    # ---- datasets -------------------------------------------------------

    @app.get("/datasets")
    def list_datasets(limit: int = 200, tenant: str = Depends(get_tenant)):
        """Newest first. ``is_newest`` is false for a dataset that has been appended to."""
        return {
            "datasets": [
                {
                    "dataset_id": d["id"],
                    "name": d["name"],
                    "rows": d["row_count"],
                    "columns": d["n_columns"],
                    "version": d["version"],
                    "parent_id": d["parent_id"],
                    "is_newest": d["is_newest"],
                    "created_at": d["created_at"].isoformat(),
                }
                for d in datasets.recent(tenant, limit)
            ]
        }

    @app.post("/datasets", status_code=201)
    def upload_dataset(file: UploadFile, tenant: str = Depends(get_tenant)):
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        try:
            ingested = ingest_csv(data)
        except DatasetError as exc:
            raise HTTPException(400, str(exc)) from exc

        enforce_quota(tenant, len(ingested.parquet))
        dataset_id = new_id()
        key = tenant_key(tenant, "datasets", dataset_id, "data.parquet")
        store.put(key, ingested.parquet)
        try:
            datasets.create(
                tenant_id=tenant,
                dataset_id=dataset_id,
                name=safe_name(file.filename),
                row_count=ingested.profile["rows"],
                profile=ingested.profile,
                object_key=key,
            )
        except Exception:
            store.delete(key)  # don't leave an orphan file behind
            raise
        queue_upload_report(tenant, dataset_id)
        return _dataset_view(datasets.get(tenant, dataset_id))

    def queue_upload_report(tenant: str, dataset_id: str) -> None:
        if settings.quality_on_upload:
            # Not counted against the tenant's queue limit: it must not eat training capacity.
            try:
                queue.enqueue("quality", _quality_payload(dataset_id, None, None), tenant_id=tenant)
            except Exception:
                # The upload succeeded; the report can still be requested with /analyze.
                log.exception("could not queue the quality report for dataset %s", dataset_id)

    @app.post("/datasets/{dataset_id}/append", status_code=201)
    def append_dataset(
        dataset_id: str,
        file: UploadFile,
        key_column: str | None = Form(default=None),
        tenant: str = Depends(get_tenant),
    ):
        """Add rows to a dataset. The file must have the same columns and types. Rows already
        there are dropped (every value equal, or the same ``key_column`` value) and counted. What
        is left becomes a *new dataset* that points at this one; the old one never changes."""
        parent = datasets.get(tenant, dataset_id)
        if parent is None:
            raise HTTPException(404, "dataset not found")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        try:
            new_frame, warnings = parse_csv(data)
        except DatasetError as exc:
            raise HTTPException(400, str(exc)) from exc
        result = combine(
            read_dataset_frame(store, parent["object_key"]),
            new_frame,
            (key_column or "").strip() or None,
        )
        profile = profile_frame(result.frame, warnings)
        buf = io.BytesIO()
        result.frame.write_parquet(buf, compression="zstd")
        enforce_quota(tenant, len(buf.getvalue()))
        child_id = new_id()
        key = tenant_key(tenant, "datasets", child_id, "data.parquet")
        store.put(key, buf.getvalue())
        try:
            datasets.create(
                tenant_id=tenant,
                dataset_id=child_id,
                name=parent["name"],
                row_count=profile["rows"],
                profile=profile,
                object_key=key,
                parent_id=parent["id"],
                version=parent["version"] + 1,
                append_info=result.report,
            )
        except psycopg.errors.UniqueViolation as exc:
            store.delete(key)
            raise HTTPException(
                409,
                "this dataset was just appended to by someone else; reload and append to "
                "the newest version",
            ) from exc
        except Exception:
            store.delete(key)
            raise
        queue_upload_report(tenant, child_id)
        return _dataset_view(datasets.get(tenant, child_id))

    @app.get("/datasets/{dataset_id}/lineage")
    def dataset_lineage(dataset_id: str, tenant: str = Depends(get_tenant)):
        """This dataset and every version it grew from, newest first."""
        chain = datasets.lineage(tenant, dataset_id)
        if not chain:
            raise HTTPException(404, "dataset not found")
        for c in chain:
            c["created_at"] = c["created_at"].isoformat()
        return {"dataset_id": dataset_id, "versions": chain}

    @app.get("/datasets/{dataset_id}")
    def get_dataset(dataset_id: str, tenant: str = Depends(get_tenant)):
        row = datasets.get(tenant, dataset_id)
        if row is None:
            raise HTTPException(404, "dataset not found")
        return _dataset_view(row)

    # ---- data quality ---------------------------------------------------

    def _over_queue_limit(tenant: str, **count_args) -> bool:
        limit = (auth.get_tenant(tenant) or {}).get("max_queued_jobs")
        return limit is not None and queue.active_count(tenant, **count_args) >= limit

    @app.post("/datasets/{dataset_id}/analyze", status_code=202)
    def analyze_dataset(
        dataset_id: str, req: AnalyzeRequest | None = None, tenant: str = Depends(get_tenant)
    ):
        """Queue a quality report for this dataset, for a target and task or without one.
        Asking again while the same report is still being built returns the same job."""
        req = req or AnalyzeRequest()
        row = datasets.get(tenant, dataset_id)
        if row is None:
            raise HTTPException(404, "dataset not found")
        if req.target is not None and req.target not in [
            c["name"] for c in row["profile"]["columns"]
        ]:
            raise HTTPException(422, f"target column '{req.target}' not found")
        payload = _quality_payload(dataset_id, req.target, req.task)
        current = queue.find_latest_job(tenant, "quality", payload)
        if current is not None and current["status"] in ("todo", "doing"):
            return {"job_id": current["id"], "status": current["status"]}
        if _over_queue_limit(tenant):
            raise HTTPException(429, "too many jobs queued or running; wait for some to finish")
        return {"job_id": queue.enqueue("quality", payload, tenant_id=tenant), "status": "todo"}

    @app.get("/datasets/{dataset_id}/report")
    def dataset_report(
        dataset_id: str,
        target: str | None = None,
        task: Task | None = None,
        tenant: str = Depends(get_tenant),
    ):
        """The quality report: ``status`` is ready (with the report), pending (202) or failed.
        Pass both target and task for the goal-specific report, neither for the basic one."""
        if (target is None) != (task is None):
            raise HTTPException(422, "give both target and task, or neither")
        if datasets.get(tenant, dataset_id) is None:
            raise HTTPException(404, "dataset not found")
        report = datasets.get_report(tenant, dataset_id, target, task)
        if report is not None:
            return {"status": "ready", "dataset_id": dataset_id, "report": report}
        job = queue.find_latest_job(tenant, "quality", _quality_payload(dataset_id, target, task))
        if job is None:
            raise HTTPException(404, "no report yet; request one with POST /datasets/{id}/analyze")
        body = {"status": "pending", "dataset_id": dataset_id, "job_id": job["id"]}
        if job["status"] in ("todo", "doing"):
            body.update(progress=job["progress"] or 0, message=job["message"])
            return JSONResponse(status_code=202, content=body)
        return {**body, "status": "failed", "error": job["error"] or f"job {job['status']}"}

    @app.post("/datasets/{dataset_id}/taskspec/validate")
    def validate_spec(dataset_id: str, spec: TaskSpec, tenant: str = Depends(get_tenant)):
        """Check a task spec against this dataset (and its quality report, if one exists).
        Nothing is changed or queued; the problems come back in plain language."""
        row = datasets.get(tenant, dataset_id)
        if row is None:
            raise HTTPException(404, "dataset not found")
        legacy = {"binary": "classification", "multiclass": "classification",
                  "regression": "regression"}.get(spec.task)  # fmt: skip
        report = None
        if spec.target and legacy:
            report = datasets.get_report(tenant, dataset_id, spec.target, legacy)
        report = report or datasets.get_report(tenant, dataset_id, None, None)
        issues = validate_task_spec(spec, row["profile"], report)
        return {"valid": not issues, "issues": [i.model_dump() for i in issues],
                "used_report": report is not None}  # fmt: skip

    # ---- prediction intents (plain-language goals) -----------------------
    # Any member may describe a goal. The model only proposes: the backend validates, the
    # person confirms, and AutoML (not the model) chooses the algorithm.

    def own_intent(intent_id: str, tenant: str) -> dict[str, Any]:
        row = intents.get(tenant, intent_id)
        if row is None:
            raise HTTPException(404, "intent not found")
        if row["status"] == "interpreting" and row["job_id"] is not None:
            job = queue.get_job(row["job_id"])
            # The job died without recording a result (every retry used, or cancelled).
            if job is not None and job["status"] in ("failed", "cancelled"):
                intents.fail(
                    tenant, intent_id, row["rounds"], "job_failed",
                    "the background job did not finish; try again",
                )  # fmt: skip
                row = intents.get(tenant, intent_id)
        elif row["status"] == "interpreting" and row["job_id"] is None:
            # the API died between recording the round and queueing its job
            age = datetime.now(UTC) - row["updated_at"]
            if age > timedelta(minutes=2):
                intents.fail(tenant, intent_id, row["rounds"], "job_failed",
                             "the request was never queued; try again")  # fmt: skip
                row = intents.get(tenant, intent_id)
        return row

    def intent_view(row: dict[str, Any]) -> dict[str, Any]:
        turns = row["turns"]
        history = []
        for t in turns:
            if t["type"] == "request":
                history.append({"question": None, "answer": t["text"]})
            elif t["type"] == "answers":
                history += [{"question": a.get("question"), "answer": a["answer"]}
                            for a in t["answers"]]  # fmt: skip
        status = row["status"]
        return {
            "intent_id": row["id"],
            "dataset_id": row["dataset_id"],
            "status": status,
            "round": row["rounds"],
            "max_rounds": MAX_ROUNDS,
            "history": history,
            "questions": row["questions"] if status == "needs_clarification" else [],
            "issues": row["validation"] if status == "needs_clarification" else [],
            "card": row["card"] if status in ("proposed", "confirmed") else None,
            "reason": row["reason"] if status == "unsupported" else None,
            "error": row["error"] if status == "failed" else None,
            "task_spec": row["task_spec"],
            "provider": row["provider"],
            "model": row["model"],
            "prompt_version": row["prompt_version"],
            "fallback_used": row["fallback_used"],
            "job_id": row["job_id"],
            "created_at": row["created_at"].isoformat(),
            "confirmed_at": row["confirmed_at"].isoformat() if row["confirmed_at"] else None,
        }

    def queue_round(tenant: str, row: dict[str, Any]) -> dict[str, Any]:
        """Queue the model call for the round ``row`` has just entered."""
        try:
            job_id = queue.enqueue(
                "interpret_intent", {"intent_id": row["id"], "round": row["rounds"]},
                tenant_id=tenant,
            )  # fmt: skip
        except Exception:
            intents.fail(tenant, row["id"], row["rounds"], "queue_error", "could not queue the job")
            raise
        intents.set_job(tenant, row["id"], row["rounds"], job_id)
        return {"intent_id": row["id"], "job_id": job_id, "status": "interpreting",
                "round": row["rounds"]}  # fmt: skip

    def need_ai(tenant: str) -> None:
        """409 llm_not_configured / llm_credential_invalid before anything is stored, so the
        UI can offer the guided form and no half-started conversation is left behind."""
        llm.resolve(tenant, "intent")
        if _over_queue_limit(tenant, exclude_task="quality"):
            raise HTTPException(429, "too many jobs queued or running; wait for some to finish")

    @app.post("/datasets/{dataset_id}/intents", status_code=202)
    def create_intent(
        dataset_id: str, req: IntentRequest, p: Principal = Depends(current_principal)
    ):
        if datasets.get(p.tenant_id, dataset_id) is None:
            raise HTTPException(404, "dataset not found")
        need_ai(p.tenant_id)
        row = intents.create(p.tenant_id, dataset_id, req.text, p.user_id)
        return queue_round(p.tenant_id, row)

    @app.get("/intents/{intent_id}")
    def get_intent(intent_id: str, tenant: str = Depends(get_tenant)):
        return intent_view(own_intent(intent_id, tenant))

    @app.post("/intents/{intent_id}/answers", status_code=202)
    def answer_intent(intent_id: str, req: AnswersRequest, tenant: str = Depends(get_tenant)):
        """Answer the open questions, or (when a proposal is showing) say what to change."""
        row = own_intent(intent_id, tenant)
        status = row["status"]
        if status not in ("needs_clarification", "proposed"):
            raise IntentConflict("intent_state", f"this intent is {status}; nothing to answer")
        if row["rounds"] >= MAX_ROUNDS:
            raise IntentConflict(
                "too_many_rounds",
                f"this has used all {MAX_ROUNDS} rounds; confirm it or use the guided form",
            )
        open_q = {}
        if status == "needs_clarification":
            open_q = {q["id"]: q["text"] for q in row["questions"]}
        seen: set[str] = set()
        answers = []
        for a in req.answers:
            if a.question_id is not None:
                if a.question_id not in open_q or a.question_id in seen:
                    raise HTTPException(422, f"'{a.question_id}' is not an open question")
                seen.add(a.question_id)
            answers.append({"question_id": a.question_id, "answer": a.answer,
                            "question": open_q.get(a.question_id)})  # fmt: skip
        turn = {
            "type": "answers",
            "answers": answers,
            "issues": [i["message"] for i in row["validation"]] if open_q else [],
        }
        need_ai(tenant)
        moved = intents.start_round(
            tenant, intent_id, (status,), turn, expected_round=row["rounds"]
        )
        if moved is None:
            raise IntentConflict("intent_state", "this intent changed; reload and try again")
        return queue_round(tenant, moved)

    @app.post("/intents/{intent_id}/retry", status_code=202)
    def retry_intent(intent_id: str, tenant: str = Depends(get_tenant)):
        """Run the model call again after it failed (provider down, key replaced ...)."""
        row = own_intent(intent_id, tenant)
        if row["status"] != "failed":
            raise IntentConflict("intent_state", f"this intent is {row['status']}, not failed")
        need_ai(tenant)
        moved = intents.start_round(
            tenant, intent_id, ("failed",), None, expected_round=row["rounds"], bump=False
        )
        if moved is None:
            raise IntentConflict("intent_state", "this intent changed; reload and try again")
        return queue_round(tenant, moved)

    @app.post("/intents/{intent_id}/confirm")
    def confirm_intent(intent_id: str, p: Principal = Depends(current_principal)):
        """Freeze the task. It is validated again against the data as it is now; what is
        stored is the validator's TaskSpec, never the model's text."""
        row = own_intent(intent_id, p.tenant_id)
        if row["status"] == "confirmed":
            return intent_view(row)  # confirming twice is harmless
        if row["status"] != "proposed":
            raise IntentConflict(
                "intent_state", f"this intent is {row['status']}; nothing to confirm"
            )
        ds = datasets.get(p.tenant_id, row["dataset_id"])
        if ds is None:
            raise HTTPException(404, "dataset not found")
        report = datasets.get_report(p.tenant_id, row["dataset_id"], None, None)
        proposal = IntentProposal.model_validate(row["proposal"])
        spec, issues = final_spec(proposal, ds["profile"], report)
        if spec is None:
            raise HTTPException(422, [i.model_dump() for i in issues])
        done = intents.confirm(p.tenant_id, intent_id, spec.model_dump(mode="json"), p.user_id)
        if done is None:
            raise IntentConflict("intent_state", "this intent changed; reload and try again")
        return intent_view(done)

    @app.post("/intents/{intent_id}/cancel")
    def cancel_intent(intent_id: str, tenant: str = Depends(get_tenant)):
        row = own_intent(intent_id, tenant)
        if row["status"] == "cancelled":
            return intent_view(row)
        done = intents.cancel(tenant, intent_id)
        if done is None:
            raise IntentConflict(
                "intent_state", f"this intent is {row['status']} and cannot be cancelled"
            )
        if row["status"] == "interpreting" and row["job_id"] is not None:
            queue.request_cancel(row["job_id"])
        return intent_view(done)

    # ---- training jobs --------------------------------------------------

    @app.post("/models/train", status_code=202)
    def train(req: TrainRequest, tenant: str = Depends(get_tenant)):
        intent = None
        if req.intent_id is not None:
            intent = intents.get(tenant, req.intent_id)
            if intent is None:
                raise HTTPException(404, "intent not found")
            if req.dataset_id is not None and req.dataset_id != intent["dataset_id"]:
                raise HTTPException(422, "this intent belongs to a different dataset")
            if intent["status"] != "confirmed":
                raise IntentConflict(
                    "intent_not_confirmed",
                    f"this intent is {intent['status']}; confirm it before training",
                )
        dataset_id = intent["dataset_id"] if intent else req.dataset_id
        row = datasets.get(tenant, dataset_id)
        if row is None:
            raise HTTPException(404, "dataset not found")
        spec = TaskSpec.model_validate(intent["task_spec"]) if intent else req.task_spec
        if spec is not None:
            report = datasets.get_report(tenant, dataset_id, None, None)
            issues = validate_task_spec(spec, row["profile"], report)
            if issues:
                raise HTTPException(422, [i.model_dump() for i in issues])
        elif req.target not in [c["name"] for c in row["profile"]["columns"]]:
            raise HTTPException(422, f"target column '{req.target}' not found")
        if intent:  # the frozen spec is what trains; the experiment will carry the intent id
            payload = {"dataset_id": dataset_id, "task_spec": spec.model_dump(mode="json"),
                       "intent_id": intent["id"]}  # fmt: skip
        else:
            payload = req.model_dump(mode="json", exclude_none=True, exclude={"model_name"})
        goal = spec.model_dump(mode="json") if spec else {"task": req.task, "target": req.target}
        return enqueue_train(tenant, payload, goal, req.model_name)

    def enqueue_train(
        tenant: str, payload: dict[str, Any], goal: dict[str, Any], model_name: str | None
    ) -> dict[str, Any]:
        """Queue a training run as a new version of ``model_name`` (default: target + kind of
        task). If that model already has a production version, the run will also score it on its
        own test rows, so the two can be compared before anything is promoted."""
        # Quality reports don't count: uploading a file must not block training.
        if _over_queue_limit(tenant, exclude_task="quality"):
            raise HTTPException(429, "too many jobs queued or running; wait for some to finish")
        versions.sync(tenant)  # so a model that just finished is already the champion
        name = model_name or default_model_name(goal)
        existing = versions.latest(tenant, name)
        if existing is not None and (
            task_family(existing["task_type"]) != task_family(goal.get("task"))
            or existing["target"] != goal.get("target")
        ):
            raise VersionConflict(
                "model_name_in_use",
                f"'{name}' is already a {task_family(existing['task_type'])} model of "
                f"'{existing['target']}'; pick another model_name",
            )
        champion = versions.production(tenant, name)
        extra: dict[str, Any] = {"model_name": name}
        if champion is not None:
            extra.update(
                champion_model_id=champion["model_id"], champion_version=champion["version"]
            )
        model_id = new_id()
        job_id = queue.enqueue(
            "train", {**payload, **extra, "model_id": model_id}, tenant_id=tenant
        )
        return {"job_id": job_id, "model_id": model_id, "model_name": name, "status": "todo"}

    def own_job(job_id: int, tenant: str) -> dict[str, Any]:
        job = queue.get_job(job_id)
        if job is None or job["tenant_id"] != tenant:
            raise HTTPException(404, "job not found")
        return job

    @app.get("/jobs/{job_id}")
    def get_job(job_id: int, tenant: str = Depends(get_tenant)):
        return _job_view(own_job(job_id, tenant))

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: int, tenant: str = Depends(get_tenant)):
        own_job(job_id, tenant)
        status = queue.request_cancel(job_id)
        if status is None:
            raise HTTPException(409, "job already finished")
        return {"job_id": job_id, "status": status, "cancel_requested": True}

    # ---- models ---------------------------------------------------------

    def resolve_model(ref: str, tenant: str) -> tuple[str, dict[str, Any] | None]:
        """A model reference is either a model id (what training returned) or a model name,
        which means the version in production now. Returns (model id, that version or None)."""
        if ID_RE.fullmatch(ref):
            return ref, None
        if not valid_model_name(ref):
            raise HTTPException(404, "model not found")
        versions.sync(tenant)
        prod = versions.production(tenant, ref)
        if prod is None:
            raise HTTPException(404, f"no production version of '{ref}'")
        return prod["model_id"], prod

    def named(prod: dict[str, Any] | None) -> dict[str, Any]:
        return (
            {} if prod is None else {"model_name": prod["model_name"], "version": prod["version"]}
        )

    @app.get("/models/{model_id}")
    def get_model(model_id: str, tenant: str = Depends(get_tenant)):
        """A model by id, or by name (its production version)."""
        model_id, prod = resolve_model(model_id, tenant)
        meta, _ = trained_model(model_id, tenant)
        return {**meta, **named(prod)}

    @app.get("/models/{model_id}/experiment")
    def get_experiment(model_id: str, tenant: str = Depends(get_tenant)):
        """How this model was chosen: the split, every candidate tried and its scores, the
        reasons for the winner, the test-set result and the promotion gate."""
        model_id, _ = resolve_model(model_id, tenant)
        _, prefix = trained_model(model_id, tenant)
        exp = experiments.get_for_model(tenant, model_id, prefix)
        if exp is None:
            raise HTTPException(404, "no experiment recorded for this model")
        return exp

    def optional_json(prefix: str, name: str) -> dict[str, Any] | None:
        """A hash-verified JSON file next to the model; None for a model trained before it
        existed."""
        try:
            return json.loads(store.get(f"{prefix}/{name}"))
        except ObjectNotFound:
            return None

    def log_predictions(
        tenant: str, model_id: str, prod: dict[str, Any] | None,
        rows: list[tuple[dict[str, Any], dict[str, Any]]],
    ) -> list[int | None]:  # fmt: skip
        """Record what was asked and answered, for drift checks. Sampled by configuration;
        never lets a logging problem fail a prediction. One id per row (None = not logged)."""
        rate = settings.prediction_log_sample_rate
        keep = [i for i in range(len(rows)) if rate >= 1 or random.random() < rate]
        ids: list[int | None] = [None] * len(rows)
        if not keep:
            return ids
        try:
            saved = monitoring.log(
                tenant, model_id, prod["model_name"] if prod else None,
                prod["version"] if prod else None, [rows[i] for i in keep],
            )  # fmt: skip
            for i, pid in zip(keep, saved, strict=True):
                ids[i] = pid
        except Exception:
            logging.getLogger("studio.api").exception("could not log predictions")
        return ids

    def forecast_response(
        tenant: str, model_id: str, prod: dict[str, Any] | None, prefix: str
    ) -> dict[str, Any]:  # fmt: skip
        fc = joblib.load(io.BytesIO(store.get(f"{prefix}/model.joblib"))).forecast()
        unc = optional_json(prefix, "uncertainty.json")
        bands = apply_forecast_interval(unc, fc["y"].to_numpy(), fc["step"].to_numpy())
        fc["ds"] = fc["ds"].dt.strftime("%Y-%m-%d")
        records = fc.to_dict(orient="records")
        if bands:
            for r, band in zip(records, bands, strict=True):
                r["lower"], r["upper"] = band["lower"], band["upper"]
        ids = log_predictions(
            tenant, model_id, prod,
            [({"series": r["series"], "ds": r["ds"]}, {"value": r["y"]}) for r in records[:500]],
        )  # fmt: skip
        for r, pid in zip(records, ids, strict=False):
            r["prediction_id"] = pid
        return {"model_id": model_id, **named(prod), "forecast": records,
                "uncertainty": _unc_status(unc)}  # fmt: skip

    def _unc_status(unc: dict[str, Any] | None) -> dict[str, Any]:
        if unc is None:
            return {"status": "unavailable", "reason": "trained before uncertainty was added"}
        keep = ("status", "method", "coverage", "reason", "test_coverage")
        return {k: unc[k] for k in keep if k in unc}

    @app.post("/models/{model_id}/predict")
    def predict(model_id: str, req: PredictRequest, tenant: str = Depends(get_tenant)):
        """Predict with a model id, or with a model name to use its production version.

        Alongside each prediction: calibrated class probabilities (classification) or a 90%
        interval (regression, forecast); with ``explain`` the columns that drove it; and
        ``warnings`` about inputs the model was not trained for. Each row is logged so the
        monitor can watch for drift; ``prediction_id`` lets you report the true outcome later."""
        model_id, prod = resolve_model(model_id, tenant)
        meta, prefix = trained_model(model_id, tenant)
        if meta.get("task_type") == "forecast":
            return forecast_response(tenant, model_id, prod, prefix)
        features = meta["numeric_features"] + meta["categorical_features"]
        raw = pd.DataFrame(req.rows)
        if not set(features) & set(raw.columns):
            raise HTTPException(422, f"rows must include some of: {features}")
        provided = set(raw.columns)
        # Missing features become NaN and are imputed; extra columns are ignored.
        raw = raw.reindex(columns=features)
        df = raw.copy()
        for col in meta["numeric_features"]:
            # Infinity is not a measurement: treat it as missing (imputed) like any bad value.
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        # store.get() verifies the SHA-256 before we hand the bytes to joblib.
        pipe = joblib.load(io.BytesIO(store.get(f"{prefix}/model.joblib")))
        unc = optional_json(prefix, "uncertainty.json")
        ref = optional_json(prefix, "reference.json")
        preds = pipe.predict(df)

        results: list[dict[str, Any]] = [{"prediction": v} for v in preds.tolist()]
        out: dict[str, Any] = {"model_id": model_id, **named(prod), "predictions": preds.tolist()}
        logged_pred: list[dict[str, Any]] = [{} for _ in results]
        if meta.get("task") == "classification":
            classes = meta["classes"]
            proba = apply_calibration(unc, pipe.predict_proba(df))
            for i, r in enumerate(results):
                r["probabilities"] = {str(c): float(proba[i, j]) for j, c in enumerate(classes)}
                logged_pred[i] = {"label": r["prediction"], "probabilities": r["probabilities"]}
                if len(classes) == 2:
                    logged_pred[i]["probability"] = float(proba[i, 1])
            out["calibration"] = _unc_status(unc)
        else:
            bands = apply_interval(unc, preds.astype(float))
            for i, r in enumerate(results):
                if bands:
                    r["interval"] = bands[i]
                logged_pred[i] = {"value": float(preds[i])}
            out["uncertainty"] = _unc_status(unc)
        if ref and ref.get("columns") is not None:
            out["warnings"] = input_warnings(ref, raw, features, provided)
        else:
            out["warnings"] = []
        if req.explain:
            exp = explain_rows(
                pipe, df, features, classes=meta.get("classes"), predicted=preds,
                transformed_mean=(ref or {}).get("transformed_mean"), top_k=req.top_k,
            )  # fmt: skip
            out["explanation"] = {k: v for k, v in exp.items() if k != "explanations"}
            for r, e in zip(results, exp.get("explanations", []), strict=False):
                r["explanation"] = e
        clean = raw.astype(object).where(raw.notna(), None)
        ids = log_predictions(
            tenant, model_id, prod, list(zip(clean.to_dict(orient="records"), logged_pred,
                                             strict=True)),
        )  # fmt: skip
        for r, pid in zip(results, ids, strict=True):
            r["prediction_id"] = pid
        out["results"] = results
        return out

    @app.get("/models/{model_id}/card")
    def model_card(model_id: str, tenant: str = Depends(get_tenant)):
        """What the model learned and how far to trust it: important columns, how it compares
        with the simple baseline, whether more data would help, weak groups, limitations."""
        model_id, prod = resolve_model(model_id, tenant)
        meta, prefix = trained_model(model_id, tenant)
        card = optional_json(prefix, "card.json")
        if card is None:
            raise HTTPException(404, "this model was trained before model cards existed")
        unc = optional_json(prefix, "uncertainty.json")
        return {
            "model_id": model_id, **named(prod), "algorithm": meta.get("algorithm"),
            "target": meta.get("target"), "task": meta.get("task_type"),
            "metrics": meta.get("metrics"), "gate": meta.get("gate"),
            "uncertainty": unc, "card": card,
        }  # fmt: skip

    # ---- live monitoring ------------------------------------------------
    # Predictions are logged; recorded outcomes ("actuals") give the true live error; a monitor
    # job compares live inputs with the training data and raises alerts. Alerts only inform:
    # nothing is retrained or promoted without a person.

    def monitored(ref: str, tenant: str) -> dict[str, Any]:
        """The registered version a monitoring request is about: a name means its production
        version; an id means that exact model."""
        versions.sync(tenant)
        if ID_RE.fullmatch(ref):
            row = versions.by_model_id(tenant, ref)
        elif valid_model_name(ref):
            row = versions.production(tenant, ref)
        else:
            row = None
        if row is None:
            raise HTTPException(404, "model not found")
        return row

    def actual_value(meta: dict[str, Any], raw: Any) -> Any:
        if meta.get("task_type") in ("regression", "forecast"):
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                raise HTTPException(422, f"actual must be a finite number, got {raw!r}")
            return float(raw)
        match = [c for c in meta["classes"] or [] if str(c) == str(raw)]
        if not match:
            raise HTTPException(422, f"actual {raw!r} is not one of the classes {meta['classes']}")
        return match[0]

    @app.post("/models/{model_id}/actuals")
    def record_actuals(model_id: str, req: ActualsRequest, tenant: str = Depends(get_tenant)):
        """Report what really happened for predictions you got earlier (by ``prediction_id``).
        Once enough are in, the monitor measures the live error. Sending one again replaces it."""
        model_id, _ = resolve_model(model_id, tenant)
        meta, _ = trained_model(model_id, tenant)
        items = [(a.prediction_id, actual_value(meta, a.actual)) for a in req.actuals]
        recorded, unknown = monitoring.record_actuals(tenant, model_id, items)
        return {"model_id": model_id, "recorded": recorded, "unknown_prediction_ids": unknown}

    def _run_view(run: dict[str, Any] | None) -> dict[str, Any] | None:
        if run is None:
            return None
        return {
            "run_id": run["id"], "version": run["version"], "status": run["status"],
            "drift": run["drift"], "n_rows": run["n_rows"], "n_actuals": run["n_actuals"],
            "ran_at": run["ran_at"], "report": run["report"],
        }  # fmt: skip

    @app.get("/models/{model_id}/monitoring")
    def get_monitoring(model_id: str, tenant: str = Depends(get_tenant)):
        """The latest monitor report for a model name, with how much has been logged."""
        row = monitored(model_id, tenant)
        name = row["model_name"]
        live = monitoring.alerts(tenant, name, "live")
        return {
            "model_name": name, "model_id": row["model_id"], "version": row["version"],
            "status": row["status"], **monitoring.counts(tenant, row["model_id"]),
            "latest_run": _run_view(monitoring.latest_run(tenant, name)),
            "open_alerts": sum(a["status"] == "open" for a in live),
            "retention_days": settings.prediction_log_retention_days,
        }  # fmt: skip

    @app.post("/models/{model_id}/monitor", status_code=202)
    def run_monitor(model_id: str, tenant: str = Depends(get_tenant)):
        """Run the monitor now for the production version of a model name."""
        row = monitored(model_id, tenant)
        if row["status"] != "production":
            raise HTTPException(409, "only the production version is monitored")
        job_id = monitoring.enqueue_monitor(queue, tenant, row["model_name"])
        if job_id is None:
            raise HTTPException(409, "a monitor run for this model is already queued")
        return {"job_id": job_id, "model_name": row["model_name"], "status": "todo"}

    def _alert_view(a: dict[str, Any]) -> dict[str, Any]:
        return {"alert_id": a["id"], **{k: v for k, v in a.items() if k != "id"}}

    @app.get("/models/{model_id}/alerts")
    def model_alerts(model_id: str, status: str = "live", tenant: str = Depends(get_tenant)):
        """Alerts for a model name. ``status``: live (open + acknowledged, the default), open,
        acknowledged, resolved or all."""
        if status not in ("live", "open", "acknowledged", "resolved", "all"):
            raise HTTPException(422, "status must be live, open, acknowledged, resolved or all")
        row = monitored(model_id, tenant) if ID_RE.fullmatch(model_id) else None
        name = row["model_name"] if row else model_id
        if row is None:
            known_name(name, tenant)
        found = monitoring.alerts(tenant, name, None if status == "all" else status)
        return {"model_name": name, "alerts": [_alert_view(a) for a in found]}

    @app.get("/alerts")
    def tenant_alerts(status: str = "live", tenant: str = Depends(get_tenant)):
        """Alerts across all of this tenant's models."""
        if status not in ("live", "open", "acknowledged", "resolved", "all"):
            raise HTTPException(422, "status must be live, open, acknowledged, resolved or all")
        found = monitoring.alerts(tenant, None, None if status == "all" else status)
        return {"alerts": [_alert_view(a) for a in found]}

    @app.post("/models/{name}/alerts/{alert_id}/acknowledge")
    def acknowledge_alert(name: str, alert_id: int, p: Principal = Depends(require_admin)):
        """Mark an open alert as seen. It stays until the condition clears."""
        known_name(name, p.tenant_id)
        done = monitoring.acknowledge(p.tenant_id, name, alert_id, p.user_id)
        if done is None:
            if monitoring.alert_exists(p.tenant_id, name, alert_id):
                raise HTTPException(409, "this alert is not open")
            raise HTTPException(404, "alert not found")
        return _alert_view(done)

    # ---- model versions -------------------------------------------------
    # A model *name* groups the versions trained under it. Exactly one version serves
    # (production); a new one must beat it on the same test rows before it replaces it.

    def known_name(name: str, tenant: str) -> list[dict[str, Any]]:
        if not valid_model_name(name):
            raise HTTPException(404, "model not found")
        versions.sync(tenant)
        found = versions.versions(tenant, name)
        if not found:
            raise HTTPException(404, "model not found")
        return found

    @app.get("/models")
    def list_models(tenant: str = Depends(get_tenant)):
        """Every model name with what is serving and how many versions it has. Models trained
        before versions existed are listed too, as version 1 of their name."""
        versions.sync(tenant)
        return {"models": versions.list_models(tenant)}

    @app.get("/models/{name}/versions")
    def model_versions(name: str, tenant: str = Depends(get_tenant)):
        return {"model_name": name, "versions": known_name(name, tenant)}

    @app.get("/models/{name}/versions/{version}")
    def model_version(name: str, version: int, tenant: str = Depends(get_tenant)):
        known_name(name, tenant)
        v = versions.get(tenant, name, version)
        if v is None:
            raise HTTPException(404, "model version not found")
        return v

    @app.get("/models/{name}/history")
    def model_history(name: str, tenant: str = Depends(get_tenant)):
        """Who registered, promoted or rolled back which version, newest first."""
        known_name(name, tenant)
        return {"model_name": name, "events": versions.history(tenant, name)}

    def verified_artifact(tenant: str, name: str, version: int | None) -> None:
        """Never put a model into production unless its file still matches what was recorded."""
        v = versions.get(tenant, name, version) if version is not None else None
        if (
            v is not None
            and hashlib.sha256(store.get(v["artifact_key"])).hexdigest() != (v["artifact_sha256"])
        ):
            raise VersionConflict("artifact_mismatch", "the model file does not match its record")

    @app.post("/models/{name}/versions/{version}/promote")
    def promote_version(
        name: str,
        version: int,
        req: PromoteRequest | None = None,
        p: Principal = Depends(require_admin),
    ):
        """Make this version the one that serves. It must have passed its gate and beaten the
        production model on the same test rows; an admin can override the comparison (not the
        gate) with ``force`` and a ``reason``. The old production version is archived."""
        req = req or PromoteRequest()
        known_name(name, p.tenant_id)
        verified_artifact(p.tenant_id, name, version)
        return versions.promote(
            p.tenant_id, name, version, actor=p.user_id, force=req.force, reason=req.reason,
            min_improvement=settings.promotion_min_improvement,
        )  # fmt: skip

    @app.post("/models/{name}/rollback")
    def rollback_model(
        name: str, req: RollbackRequest | None = None, p: Principal = Depends(require_admin)
    ):
        """Put the previous production version back (or ``to_version``). The version it
        replaces is archived, not deleted, so you can roll forward again."""
        req = req or RollbackRequest()
        known_name(name, p.tenant_id)
        verified_artifact(p.tenant_id, name, req.to_version)
        return versions.rollback(
            p.tenant_id, name, actor=p.user_id, to_version=req.to_version, reason=req.reason
        )

    # ---- retraining -----------------------------------------------------

    def retrain_plan(tenant: str, name: str, dataset_id: str | None) -> dict[str, Any]:
        known_name(name, tenant)
        base = versions.production(tenant, name) or versions.latest(tenant, name)
        old = datasets.get(tenant, base["dataset_id"])
        new_id_ = dataset_id or datasets.newest_descendant(tenant, base["dataset_id"])
        new = datasets.get(tenant, new_id_)
        if old is None or new is None:
            raise HTTPException(404, "dataset not found")
        spec_dict = experiments.task_spec(tenant, base["model_id"])
        if spec_dict is None:
            raise HTTPException(409, "the task of this model was not recorded; train it again")
        spec = TaskSpec.model_validate(spec_dict)
        old_x = new_x = None
        time_col = spec_time_column(spec)
        if time_col and old["id"] != new["id"]:
            old_x = time_extent(read_dataset_frame(store, old["object_key"]), time_col)
            new_x = time_extent(read_dataset_frame(store, new["object_key"]), time_col)
        decision = decide(
            old_rows=old["row_count"], new_rows=new["row_count"], old_extent=old_x,
            new_extent=new_x, drift=monitoring.drift_flag(tenant, name),
            new_rows_pct=settings.retrain_new_rows_pct, new_time_pct=settings.retrain_new_time_pct,
        )  # fmt: skip
        return {
            "model_name": name,
            "base_version": base["version"],
            "dataset_id": new["id"],
            "spec": spec,
            "new": new,
            "decision": decision,
        }

    @app.get("/models/{name}/retrain-check")
    def retrain_check(name: str, dataset_id: str | None = None, tenant: str = Depends(get_tenant)):
        """Should this model be retrained on a newer dataset? Compares the dataset the current
        version was trained on with ``dataset_id`` (default: the newest one grown from it)."""
        plan = retrain_plan(tenant, name, dataset_id)
        return {k: plan[k] for k in ("model_name", "base_version", "dataset_id", "decision")}

    @app.post("/models/{name}/retrain", status_code=202)
    def retrain(name: str, req: RetrainRequest | None = None, tenant: str = Depends(get_tenant)):
        """Train a new version of this model on a newer dataset (a full retrain). It is queued as
        a candidate: it is scored against the production model and must be promoted, so nothing
        changes for the people using the model until it has proven itself."""
        req = req or RetrainRequest()
        plan = retrain_plan(tenant, name, req.dataset_id)
        decision = plan["decision"]
        if not decision["retrain"] and not req.force:
            raise IntentConflict(
                "retrain_not_needed", f"no retraining needed: {decision['summary']}"
            )
        new = plan["new"]
        report = datasets.get_report(tenant, new["id"], None, None)
        if report is None:
            raise IntentConflict(
                "report_pending",
                "the new dataset has no quality report yet; wait for it or run POST "
                "/datasets/{id}/analyze first, so leaking columns are excluded",
            )
        issues = validate_task_spec(plan["spec"], new["profile"], report)
        if issues:
            raise HTTPException(422, [i.model_dump() for i in issues])
        spec_json = plan["spec"].model_dump(mode="json")
        out = enqueue_train(
            tenant, {"dataset_id": new["id"], "task_spec": spec_json}, spec_json, name
        )
        return {**out, "dataset_id": new["id"], "decision": decision}

    # ---- AI providers (Settings) -----------------------------------------
    # Admins manage credentials; any member may see which provider and model are in use.
    # Keys are write-only: no response ever contains one, only the last four characters.

    @app.get("/llm/providers")
    def llm_providers(who: Principal = Depends(current_principal)):
        return {
            # "available", "blocked" (the platform owner turned it off for this workspace) or
            # "none": lets Settings tell "turned off" from "not configured".
            "platform_ai": llm.platform_state(who.tenant_id if who else None),
            "providers": [
                {
                    "id": p.id,
                    "label": p.label,
                    "needs_key": p.needs_key,
                    "note": p.note,
                    "structured_output": "json_schema" if p.supports_json_schema else "json_mode",
                }
                for p in PROVIDERS.values()
            ],
            "encryption_ready": llm.secrets_ready,
        }

    @app.get("/llm/credentials")
    def llm_credentials(p: Principal = Depends(require_admin)):
        return llm.list_credentials(p.tenant_id)

    @app.post("/llm/credentials", status_code=201)
    def llm_add_credential(req: NewCredentialRequest, p: Principal = Depends(require_admin)):
        key = req.api_key.get_secret_value() if req.api_key else None
        return llm.create_credential(p, req.provider, key, req.label)

    @app.put("/llm/credentials/{credential_id}")
    def llm_rotate_credential(
        credential_id: str, req: RotateCredentialRequest, p: Principal = Depends(require_admin)
    ):
        return llm.rotate_credential(p, credential_id, req.api_key.get_secret_value())

    @app.delete("/llm/credentials/{credential_id}")
    def llm_remove_credential(credential_id: str, p: Principal = Depends(require_admin)):
        return llm.remove_credential(p, credential_id)

    @app.get("/llm/credentials/{credential_id}/models")
    def llm_models(credential_id: str, p: Principal = Depends(require_admin)):
        return {"models": llm.list_models(p.tenant_id, credential_id)}

    @app.post("/llm/credentials/{credential_id}/test")
    def llm_test(
        credential_id: str, req: TestConnectionRequest, p: Principal = Depends(require_admin)
    ):
        """Always 200 with ``ok`` and a categorised ``error_code``: a failed test is a result."""
        return llm.test(p, credential_id, req.model).view()

    @app.get("/llm/active")
    def llm_active(p: Principal = Depends(current_principal)):
        return llm.active(p.tenant_id)

    @app.put("/llm/active/{feature}")
    def llm_activate(feature: str, req: ActivateRequest, p: Principal = Depends(require_admin)):
        """Tests the model (and each fallback) first; an untested model is never activated."""
        return llm.activate(
            p, feature, req.credential_id, req.model, [f.model_dump() for f in req.fallbacks]
        )

    @app.delete("/llm/active/{feature}")
    def llm_deactivate(feature: str, p: Principal = Depends(require_admin)):
        if not llm.deactivate(p, feature):
            raise HTTPException(404, "nothing is active for this feature")
        return {"feature": feature, "active": False}

    @app.get("/llm/audit")
    def llm_audit(limit: int = 100, p: Principal = Depends(require_admin)):
        return llm.audit_log(p.tenant_id, limit)

    return app
