"""API. Training is a background job: POST /models/train returns 202 and a job id,
a worker process does the training, and clients poll GET /jobs/{id}.

Storage: every dataset and model artifact is an object under
``tenants/<tenant>/...``, recorded with its SHA-256 and verified on every read.

Known shortcuts, each replaced in a later phase:
every request is the default tenant, no authentication (Phase 4);
artifacts are hash-checked but not yet signed (Phase 6).
"""

import io
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import studio
from studio.config import get_settings
from studio.datasets import DatasetError, DatasetRepo, ingest_csv, safe_name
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


def get_tenant() -> str:
    """The tenant making this request. Phase 4 replaces this with authentication;
    everything below already takes the tenant as an explicit parameter."""
    return get_settings().default_tenant


class TrainRequest(BaseModel):
    dataset_id: str
    target: str
    task: Task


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


def create_app(storage_dir: str | Path | None = None, database_url: str | None = None) -> FastAPI:
    settings = get_settings()
    dsn = database_url or settings.database_url
    app = FastAPI(title="AI/ML Engineering Studio", version=studio.__version__)
    store = ObjectStore(LocalBackend(storage_dir or settings.storage_dir), ObjectRegistry(dsn))
    datasets = DatasetRepo(dsn)
    queue = Queue(dsn)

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
        job = queue.find_train_job(model_id)
        if job is None or job["payload"].get("tenant_id") != tenant:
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
        return _dataset_view(datasets.get(tenant, dataset_id))

    @app.get("/datasets/{dataset_id}")
    def get_dataset(dataset_id: str, tenant: str = Depends(get_tenant)):
        row = datasets.get(tenant, dataset_id)
        if row is None:
            raise HTTPException(404, "dataset not found")
        return _dataset_view(row)

    # ---- training jobs --------------------------------------------------

    @app.post("/models/train", status_code=202)
    def train(req: TrainRequest, tenant: str = Depends(get_tenant)):
        row = datasets.get(tenant, req.dataset_id)
        if row is None:
            raise HTTPException(404, "dataset not found")
        if req.target not in [c["name"] for c in row["profile"]["columns"]]:
            raise HTTPException(422, f"target column '{req.target}' not found")
        model_id = new_id()
        job_id = queue.enqueue(
            "train", {**req.model_dump(), "model_id": model_id, "tenant_id": tenant}
        )
        return {"job_id": job_id, "model_id": model_id, "status": "todo"}

    def own_job(job_id: int, tenant: str) -> dict[str, Any]:
        job = queue.get_job(job_id)
        owner = job and (job["payload"].get("tenant_id") or settings.default_tenant)
        if job is None or owner != tenant:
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

    @app.post("/models/{model_id}/predict")
    def predict(model_id: str, req: PredictRequest, tenant: str = Depends(get_tenant)):
        meta, prefix = trained_model(model_id, tenant)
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

    return app
