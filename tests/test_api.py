import io

import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from tests.test_train import make_df


@pytest.fixture
def client(clean_db, store):
    return TestClient(create_app(store.root, clean_db))


def upload(client, df):
    buf = io.BytesIO(df.to_csv(index=False).encode())
    return client.post("/datasets", files={"file": ("d.csv", buf, "text/csv")})


def start_training(client, ds, target="spend", task="regression"):
    return client.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": target, "task": task},
    )


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_train_is_a_background_job_then_predict(client, worker):
    ds = upload(client, make_df()).json()
    assert ds["rows"] == 200

    r = start_training(client, ds)
    assert r.status_code == 202, r.text
    started = r.json()
    job_id, model_id = started["job_id"], started["model_id"]

    # Before a worker picks it up: job is queued, model is not ready.
    assert client.get(f"/jobs/{job_id}").json()["status"] == "todo"
    not_ready = client.get(f"/models/{model_id}")
    assert not_ready.status_code == 404 and "not ready" in not_ready.json()["detail"]

    assert worker.run_once() is True

    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "done" and job["progress"] == 100 and job["model_id"] == model_id
    model = client.get(f"/models/{model_id}").json()
    assert model["metrics"]["r2"] > 0.8

    r = client.post(
        f"/models/{model_id}/predict",
        json={"rows": [{"age": 40, "city": "a"}, {"age": 40, "city": "b"}]},
    )
    assert r.status_code == 200
    a, b = r.json()["predictions"]
    assert a > b  # city "a" adds ~200 in the synthetic data


def test_unusable_data_fails_the_job_with_a_clear_reason_and_no_retry(client, worker):
    ds = upload(client, make_df().head(10)).json()  # fewer rows than the minimum
    job_id = start_training(client, ds).json()["job_id"]
    worker.run_once()
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed" and job["attempts"] == 1
    assert "at least" in job["error"]


def test_cancel_endpoint(client):
    ds = upload(client, make_df()).json()
    job_id = start_training(client, ds).json()["job_id"]
    r = client.post(f"/jobs/{job_id}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert client.post(f"/jobs/{job_id}/cancel").status_code == 409
    assert client.post("/jobs/999999/cancel").status_code == 404
    assert client.get("/jobs/999999").status_code == 404


def test_bad_uploads(client):
    r = client.post("/datasets", files={"file": ("d.csv", io.BytesIO(b""), "text/csv")})
    assert r.status_code == 400
    r = client.post("/datasets", files={"file": ("d.csv", io.BytesIO(b"a,b\n"), "text/csv")})
    assert r.status_code == 400


def test_train_request_validation(client):
    ds = upload(client, make_df()).json()
    assert start_training(client, ds, target="nope").status_code == 422
    assert start_training(client, ds, task="magic").status_code == 422
    r = client.post(
        "/models/train", json={"dataset_id": "0" * 32, "target": "x", "task": "regression"}
    )
    assert r.status_code == 404


@pytest.mark.parametrize("bad", ["../../etc/passwd", "..%2F..%2Fx", "ABC", "g" * 32])
def test_ids_cannot_escape_storage(client, bad):
    assert client.get(f"/models/{bad}").status_code == 404
    assert client.get(f"/datasets/{bad}").status_code == 404
    r = client.post(f"/models/{bad}/predict", json={"rows": [{"age": 1}]})
    assert r.status_code == 404
    r = client.post("/models/train", json={"dataset_id": bad, "target": "x", "task": "regression"})
    assert r.status_code == 404


def test_predict_rejects_unrelated_columns(client, worker):
    ds = upload(client, make_df()).json()
    model_id = start_training(client, ds).json()["model_id"]
    worker.run_once()
    r = client.post(f"/models/{model_id}/predict", json={"rows": [{"zzz": 1}]})
    assert r.status_code == 422
