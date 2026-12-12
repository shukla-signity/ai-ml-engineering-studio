"""Phase 1 API: upload a CSV, train a model (synchronously), predict.

Known shortcuts, each replaced in a later phase:
training blocks the request (Phase 2), no auth or tenants (Phase 4),
artifacts are unsigned joblib (Phase 6).
"""

import io
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import studio
from studio.config import get_settings
from studio.ml.train import Task, TrainingError, train_model
from studio.storage.local import InvalidIdError, LocalStore

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PREDICT_ROWS = 1000


class TrainRequest(BaseModel):
    dataset_id: str
    target: str
    task: Task


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_PREDICT_ROWS)


def create_app(storage_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="AI/ML Engineering Studio", version=studio.__version__)
    store = LocalStore(storage_dir or get_settings().storage_dir)

    def get_store() -> LocalStore:
        return store

    @app.exception_handler(InvalidIdError)
    def _bad_id(_, exc: InvalidIdError):
        return JSONResponse(status_code=404, content={"detail": "not found"})

    @app.get("/health")
    def health():
        return {"status": "ok", "version": studio.__version__}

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

    @app.post("/models/train", status_code=201)
    def train(req: TrainRequest, store: LocalStore = Depends(get_store)):
        if not store.exists("datasets", req.dataset_id, "data.csv"):
            raise HTTPException(404, "dataset not found")
        df = pd.read_csv(store.path("datasets", req.dataset_id, "data.csv"))
        try:
            pipe, info = train_model(df, req.target, req.task)
        except TrainingError as exc:
            raise HTTPException(422, str(exc)) from exc
        model_id = store.new_id()
        path = store.path("models", model_id, "model.joblib")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, path)
        meta = {"model_id": model_id, "dataset_id": req.dataset_id, **info}
        store.write_json("models", model_id, "meta.json", meta)
        return meta

    @app.get("/models/{model_id}")
    def get_model(model_id: str, store: LocalStore = Depends(get_store)):
        try:
            return store.read_json("models", model_id, "meta.json")
        except FileNotFoundError:
            raise HTTPException(404, "model not found") from None

    @app.post("/models/{model_id}/predict")
    def predict(model_id: str, req: PredictRequest, store: LocalStore = Depends(get_store)):
        try:
            meta = store.read_json("models", model_id, "meta.json")
        except FileNotFoundError:
            raise HTTPException(404, "model not found") from None
        features = meta["numeric_features"] + meta["categorical_features"]
        df = pd.DataFrame(req.rows)
        if not set(features) & set(df.columns):
            raise HTTPException(422, f"rows must include some of: {features}")
        # Missing features become NaN and are imputed; extra columns are ignored.
        df = df.reindex(columns=features)
        for col in meta["numeric_features"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        pipe = joblib.load(store.path("models", model_id, "model.joblib"))
        preds = pipe.predict(df)
        return {"model_id": model_id, "predictions": preds.tolist()}

    return app
