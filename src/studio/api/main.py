"""API. Training is a background job: POST /models/train returns 202 and a job id,
a worker process does the training, and clients poll GET /jobs/{id}.

Known shortcuts, each replaced in a later phase:
no auth or tenants (Phase 4), artifacts are unsigned joblib (Phase 6).
"""

import io
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import studio
from studio.config import get_settings
from studio.ml.train import Task
from studio.storage.local import InvalidIdError, LocalStore
from studio.worker.queue import Queue

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PREDICT_ROWS = 1000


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


def create_app(storage_dir: str | Path | None = None, database_url: str | None = None) -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="AI/ML Engineering Studio", version=studio.__version__)
    store = LocalStore(storage_dir or settings.storage_dir)
    queue = Queue(database_url or settings.database_url)

    def get_store() -> LocalStore:
        return store

    def get_queue() -> Queue:
        return queue

    @app.exception_handler(InvalidIdError)
    def _bad_id(_, exc: InvalidIdError):
        return JSONResponse(status_code=404, content={"detail": "not found"})

    def trained_model(model_id: str) -> tuple[dict[str, Any], Path]:
        """Resolve a model through the database: the job that finished it says where
        its files are. Returns (metadata, directory)."""
        store.check_id(model_id)
        job = queue.find_train_job(model_id)
        if job is None:
            raise HTTPException(404, "model not found")
        if job["status"] != "done":
            raise HTTPException(404, f"model not ready: job {job['id']} is {job['status']}")
        directory = store.resolve_output(job["output_key"])
        meta = json.loads((directory / "meta.json").read_text())
        return {"model_id": model_id, "job_id": job["id"], **meta}, directory

    @app.get("/health")
    def health():
        return {"status": "ok", "version": studio.__version__}

    # ---- datasets -------------------------------------------------------

    @app.post("/datasets", status_code=201)
    def upload_dataset(file: UploadFile, store: LocalStore = Depends(get_store)):
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        try:
            df = pd.read_csv(io.BytesIO(data))
        except Exception as exc:
            raise HTTPException(400, "could not parse file as CSV") from exc
        if df.empty:
            raise HTTPException(400, "CSV has no rows")
        dataset_id = store.new_id()
        store.write_bytes("datasets", dataset_id, "data.csv", data)
        columns = [{"name": c, "dtype": str(t)} for c, t in df.dtypes.items()]
        meta = {"dataset_id": dataset_id, "rows": len(df), "columns": columns}
        store.write_json("datasets", dataset_id, "meta.json", meta)
        return meta

    @app.get("/datasets/{dataset_id}")
    def get_dataset(dataset_id: str, store: LocalStore = Depends(get_store)):
        try:
            return store.read_json("datasets", dataset_id, "meta.json")
        except FileNotFoundError:
            raise HTTPException(404, "dataset not found") from None

    # ---- training jobs --------------------------------------------------

    @app.post("/models/train", status_code=202)
    def train(
        req: TrainRequest,
        store: LocalStore = Depends(get_store),
        queue: Queue = Depends(get_queue),
    ):
        try:
            ds = store.read_json("datasets", req.dataset_id, "meta.json")
        except FileNotFoundError:
            raise HTTPException(404, "dataset not found") from None
        if req.target not in [c["name"] for c in ds["columns"]]:
            raise HTTPException(422, f"target column '{req.target}' not found")
        model_id = store.new_id()
        job_id = queue.enqueue("train", {**req.model_dump(), "model_id": model_id})
        return {"job_id": job_id, "model_id": model_id, "status": "todo"}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: int, queue: Queue = Depends(get_queue)):
        job = queue.get_job(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return _job_view(job)

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: int, queue: Queue = Depends(get_queue)):
        if queue.get_job(job_id) is None:
            raise HTTPException(404, "job not found")
        status = queue.request_cancel(job_id)
        if status is None:
            raise HTTPException(409, "job already finished")
        return {"job_id": job_id, "status": status, "cancel_requested": True}

    # ---- models ---------------------------------------------------------

    @app.get("/models/{model_id}")
    def get_model(model_id: str):
        meta, _ = trained_model(model_id)
        return meta

    @app.post("/models/{model_id}/predict")
    def predict(model_id: str, req: PredictRequest):
        meta, directory = trained_model(model_id)
        features = meta["numeric_features"] + meta["categorical_features"]
        df = pd.DataFrame(req.rows)
        if not set(features) & set(df.columns):
            raise HTTPException(422, f"rows must include some of: {features}")
        # Missing features become NaN and are imputed; extra columns are ignored.
        df = df.reindex(columns=features)
        for col in meta["numeric_features"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        pipe = joblib.load(directory / "model.joblib")
        preds = pipe.predict(df)
        return {"model_id": model_id, "predictions": preds.tolist()}

    return app
