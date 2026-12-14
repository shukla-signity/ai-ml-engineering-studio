"""API. Training is a background job: POST /models/train returns 202 and a job id,
a worker process does the training, and clients poll GET /jobs/{id}.

Storage: every dataset and model artifact is an object under
``tenants/<tenant>/...``, recorded with its SHA-256 and verified on every read.

Authentication: every endpoint except /health needs ``Authorization: Bearer <api key>``.
The key identifies a user and therefore exactly one tenant; the tenant is never taken
from the request body, URL or headers. A resource that belongs to another tenant is
indistinguishable from one that doesn't exist (404).

Known shortcut, replaced in a later phase:
artifacts are hash-checked but not yet signed (Phase 6).
"""

import io
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

import studio
from studio.auth import AuthError, AuthRepo, Forbidden, Principal, Role
from studio.config import get_settings
from studio.datasets import DatasetError, DatasetRepo, ingest_csv, safe_name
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
from studio.ml.taskspec import TaskSpec, validate_task_spec
from studio.ml.train import Task
from studio.storage.base import IntegrityError
from studio.storage.keys import InvalidIdError, check_id, new_id, tenant_key, tenant_of
from studio.storage.local import LocalBackend
from studio.storage.objects import ObjectStore
from studio.storage.registry import ObjectRegistry
from studio.worker.queue import Queue

log = logging.getLogger("studio.api")

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PREDICT_ROWS = 1000


class NewUserRequest(BaseModel):
    email: str = Field(max_length=254)
    role: Role = "member"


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


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_PREDICT_ROWS)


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
    store = ObjectStore(LocalBackend(storage_dir or settings.storage_dir), ObjectRegistry(dsn))
    datasets = DatasetRepo(dsn)
    experiments = ExperimentRepo(dsn)
    intents = IntentRepo(dsn)
    queue = Queue(dsn)
    auth = AuthRepo(dsn)
    llm = LLMConfigManager(dsn, settings, llm_transport)

    def current_principal(authorization: str | None = Header(default=None)) -> Principal:
        """Authenticate the request. Every failure is the same 401, so a caller can't
        tell a wrong key from a revoked, expired or disabled one."""
        scheme, _, token = (authorization or "").partition(" ")
        principal = auth.authenticate(token.strip()) if scheme.lower() == "bearer" else None
        if principal is None:
            raise HTTPException(
                401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"}
            )
        return principal

    def get_tenant(principal: Principal = Depends(current_principal)) -> str:
        return principal.tenant_id

    def require_admin(principal: Principal = Depends(current_principal)) -> Principal:
        if not principal.at_least("admin"):
            raise HTTPException(403, "this needs the admin or owner role")
        return principal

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
        return {"tenant": p.tenant_id, "user_id": p.user_id, "email": p.email, "role": p.role}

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

    # ---- datasets -------------------------------------------------------

    @app.post("/datasets", status_code=201)
    def upload_dataset(file: UploadFile, tenant: str = Depends(get_tenant)):
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        try:
            ingested = ingest_csv(data)
        except DatasetError as exc:
            raise HTTPException(400, str(exc)) from exc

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
        if settings.quality_on_upload:
            # Not counted against the tenant's queue limit: it must not eat training capacity.
            try:
                queue.enqueue("quality", _quality_payload(dataset_id, None, None), tenant_id=tenant)
            except Exception:
                # The upload succeeded; the report can still be requested with /analyze.
                log.exception("could not queue the quality report for dataset %s", dataset_id)
        return _dataset_view(datasets.get(tenant, dataset_id))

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
        # Quality reports don't count: uploading a file must not block training.
        if _over_queue_limit(tenant, exclude_task="quality"):
            raise HTTPException(429, "too many jobs queued or running; wait for some to finish")
        model_id = new_id()
        if intent:  # the frozen spec is what trains; the experiment will carry the intent id
            payload = {"dataset_id": dataset_id, "task_spec": spec.model_dump(mode="json"),
                       "intent_id": intent["id"]}  # fmt: skip
        else:
            payload = req.model_dump(mode="json", exclude_none=True)
        job_id = queue.enqueue("train", {**payload, "model_id": model_id}, tenant_id=tenant)
        return {"job_id": job_id, "model_id": model_id, "status": "todo"}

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

    @app.get("/models/{model_id}")
    def get_model(model_id: str, tenant: str = Depends(get_tenant)):
        meta, _ = trained_model(model_id, tenant)
        return meta

    @app.get("/models/{model_id}/experiment")
    def get_experiment(model_id: str, tenant: str = Depends(get_tenant)):
        """How this model was chosen: the split, every candidate tried and its scores, the
        reasons for the winner, the test-set result and the promotion gate."""
        _, prefix = trained_model(model_id, tenant)
        exp = experiments.get_for_model(tenant, model_id, prefix)
        if exp is None:
            raise HTTPException(404, "no experiment recorded for this model")
        return exp

    @app.post("/models/{model_id}/predict")
    def predict(model_id: str, req: PredictRequest, tenant: str = Depends(get_tenant)):
        meta, prefix = trained_model(model_id, tenant)
        if meta.get("task_type") == "forecast":
            fc = joblib.load(io.BytesIO(store.get(f"{prefix}/model.joblib"))).forecast()
            fc["ds"] = fc["ds"].dt.strftime("%Y-%m-%d")
            return {"model_id": model_id, "forecast": fc.to_dict(orient="records")}
        features = meta["numeric_features"] + meta["categorical_features"]
        df = pd.DataFrame(req.rows)
        if not set(features) & set(df.columns):
            raise HTTPException(422, f"rows must include some of: {features}")
        # Missing features become NaN and are imputed; extra columns are ignored.
        df = df.reindex(columns=features)
        for col in meta["numeric_features"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        # store.get() verifies the SHA-256 before we hand the bytes to joblib.
        pipe = joblib.load(io.BytesIO(store.get(f"{prefix}/model.joblib")))
        preds = pipe.predict(df)
        return {"model_id": model_id, "predictions": preds.tolist()}

    # ---- AI providers (Settings) -----------------------------------------
    # Admins manage credentials; any member may see which provider and model are in use.
    # Keys are write-only: no response ever contains one, only the last four characters.

    @app.get("/llm/providers")
    def llm_providers(_: Principal = Depends(current_principal)):
        return {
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
