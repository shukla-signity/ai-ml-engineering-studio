import io

import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from tests.test_train import make_df


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path))


def upload(client, df):
    buf = io.BytesIO(df.to_csv(index=False).encode())
    return client.post("/datasets", files={"file": ("d.csv", buf, "text/csv")})


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_full_flow_upload_train_predict(client):
    r = upload(client, make_df())
    assert r.status_code == 201
    ds = r.json()
    assert ds["rows"] == 200

    r = client.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression"},
    )
    assert r.status_code == 201, r.text
    model = r.json()
    assert model["metrics"]["r2"] > 0.8

    r = client.post(
        f"/models/{model['model_id']}/predict",
        json={"rows": [{"age": 40, "city": "a"}, {"age": 40, "city": "b"}]},
    )
    assert r.status_code == 200
    a, b = r.json()["predictions"]
    assert a > b  # city "a" adds ~200 in the synthetic data


def test_bad_uploads(client):
    r = client.post("/datasets", files={"file": ("d.csv", io.BytesIO(b""), "text/csv")})
    assert r.status_code == 400
    r = client.post("/datasets", files={"file": ("d.csv", io.BytesIO(b"a,b\n"), "text/csv")})
    assert r.status_code == 400


def test_train_errors(client):
    ds = upload(client, make_df()).json()
    r = client.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "nope", "task": "regression"},
    )
    assert r.status_code == 422
    r = client.post(
        "/models/train", json={"dataset_id": "0" * 32, "target": "x", "task": "regression"}
    )
    assert r.status_code == 404
    r = client.post(
        "/models/train", json={"dataset_id": ds["dataset_id"], "target": "x", "task": "magic"}
    )
    assert r.status_code == 422


@pytest.mark.parametrize("bad", ["../../etc/passwd", "..%2F..%2Fx", "ABC", "g" * 32])
def test_ids_cannot_escape_storage(client, bad):
    assert client.get(f"/models/{bad}").status_code == 404
    assert client.get(f"/datasets/{bad}").status_code == 404
    r = client.post(f"/models/{bad}/predict", json={"rows": [{"age": 1}]})
    assert r.status_code == 404
    r = client.post("/models/train", json={"dataset_id": bad, "target": "x", "task": "regression"})
    assert r.status_code == 404


def test_predict_rejects_unrelated_columns(client):
    ds = upload(client, make_df()).json()
    m = client.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression"},
    ).json()
    r = client.post(f"/models/{m['model_id']}/predict", json={"rows": [{"zzz": 1}]})
    assert r.status_code == 422
