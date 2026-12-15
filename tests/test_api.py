import io

import pytest
from fastapi.testclient import TestClient

from studio.api import main as api
from studio.api.main import create_app
from studio.storage.keys import attempt_prefix
from tests.conftest import make_tenant
from tests.test_train import make_df

OTHER = "globex"
MINE = "acme"


@pytest.fixture(autouse=True)
def _no_upload_report(monkeypatch):
    """These tests are about upload and training mechanics and call worker.run_once() to run
    the training job. A quality job queued by every upload would be claimed first, so it
    is switched off here. The upload-time report is covered in test_quality_api.py."""
    monkeypatch.setenv("STUDIO_QUALITY_ON_UPLOAD", "false")


@pytest.fixture
def app(clean_db, storage_root):
    return create_app(storage_root, clean_db)


@pytest.fixture
def me(auth):
    return make_tenant(auth, MINE)


@pytest.fixture
def them(auth):
    return make_tenant(auth, OTHER)


@pytest.fixture
def client(app, me):
    """Requests authenticated as tenant acme's owner."""
    return TestClient(app, headers=me.h)


@pytest.fixture
def other_client(app, them):
    """Requests authenticated as tenant globex's owner, against the same server."""
    return TestClient(app, headers=them.h)


def upload(client, df=None, raw: bytes | None = None, name="d.csv"):
    data = (
        raw
        if raw is not None
        else (df if df is not None else make_df()).to_csv(index=False).encode()
    )
    return client.post("/datasets", files={"file": (name, io.BytesIO(data), "text/csv")})


def start_training(client, ds, target="spend", task="regression"):
    return client.post(
        "/models/train", json={"dataset_id": ds["dataset_id"], "target": target, "task": task}
    )


def trained(client, worker, df=None):
    ds = upload(client, df).json()
    started = start_training(client, ds).json()
    assert worker.run_once() is True
    return ds, started


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


# ---- datasets -------------------------------------------------------------------


def test_upload_returns_profile_hash_and_stores_a_verified_parquet_object(client, store):
    r = upload(client, name="../../sales data.csv")
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["rows"] == 200 and ds["name"] == "sales data.csv"
    assert {c["name"]: c["dtype"] for c in ds["columns"]} == {
        "age": "integer",
        "city": "string",
        "spend": "float",
        "big": "boolean",
    }
    key = f"tenants/acme/datasets/{ds['dataset_id']}/data.parquet"
    assert store.registry.get(key).sha256 == ds["sha256"]
    assert store.get(key)[:4] == b"PAR1"  # a real Parquet file
    assert client.get(f"/datasets/{ds['dataset_id']}").json() == ds


def test_upload_surfaces_data_quality_warnings(client):
    raw = b"a,b\n" + b"".join(f"{i},same\n".encode() for i in range(30))
    ds = upload(client, raw=raw).json()
    assert {(w["column"], w["code"]) for w in ds["warnings"]} == {("b", "constant")}


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"", "empty"),
        (b"a,b\n", "no data rows"),
        (b"a,a\n1,2\n", "duplicate column name"),
        ("a\ncaf\xe9\n".encode("latin1"), "UTF-8"),
    ],
)
def test_bad_uploads_are_400_with_a_helpful_message(client, store, raw, message):
    r = upload(client, raw=raw)
    assert r.status_code == 400 and message in r.json()["detail"]
    assert store.backend.list_keys("tenants/acme") == []  # nothing was stored


def test_oversized_upload_is_413(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 100)
    assert upload(client, raw=b"a\n" + b"1\n" * 100).status_code == 413


def test_failed_db_insert_does_not_leave_an_orphan_file(client, store, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr("studio.api.main.DatasetRepo.create", boom)
    with pytest.raises(RuntimeError):
        upload(client)
    assert store.backend.list_keys("tenants/acme") == []


# ---- training and prediction ------------------------------------------------------


def test_train_is_a_background_job_then_predict(client, worker, store):
    ds = upload(client).json()
    r = start_training(client, ds)
    assert r.status_code == 202, r.text
    job_id, model_id = r.json()["job_id"], r.json()["model_id"]

    assert client.get(f"/jobs/{job_id}").json()["status"] == "todo"
    not_ready = client.get(f"/models/{model_id}")
    assert not_ready.status_code == 404 and "not ready" in not_ready.json()["detail"]

    assert worker.run_once() is True

    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "done" and job["progress"] == 100 and job["model_id"] == model_id
    model = client.get(f"/models/{model_id}").json()
    assert model["metrics"]["r2"] > 0.8

    # Artifacts live in the attempt-scoped, tenant-scoped prefix, each with a recorded hash.
    prefix = attempt_prefix("acme", job_id, 1)
    assert store.backend.list_keys(prefix) == [
        f"{prefix}/{f}"
        for f in ("card.json", "meta.json", "model.joblib", "reference.json", "uncertainty.json")
    ]
    assert all(store.registry.get(k) for k in store.backend.list_keys(prefix))

    r = client.post(
        f"/models/{model_id}/predict",
        json={"rows": [{"age": 40, "city": "a"}, {"age": 40, "city": "b"}]},
    )
    assert r.status_code == 200
    a, b = r.json()["predictions"]
    assert a > b  # city "a" adds ~200 in the synthetic data
    # Each row also carries a 90% interval, and the old `predictions` list is unchanged.
    first = r.json()["results"][0]
    assert first["prediction"] == a
    assert first["interval"]["lower"] <= a <= first["interval"]["upper"]
    assert first["interval"]["coverage"] == 0.9 and first["prediction_id"] > 0


def test_unusable_data_fails_the_job_with_a_clear_reason_and_no_retry(client, worker):
    ds = upload(client, make_df().head(10)).json()  # fewer rows than the minimum
    job_id = start_training(client, ds).json()["job_id"]
    worker.run_once()
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed" and job["attempts"] == 1
    assert "at least" in job["error"]


def test_cancel_endpoint(client):
    ds = upload(client).json()
    job_id = start_training(client, ds).json()["job_id"]
    r = client.post(f"/jobs/{job_id}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert client.post(f"/jobs/{job_id}/cancel").status_code == 409
    assert client.post("/jobs/999999/cancel").status_code == 404
    assert client.get("/jobs/999999").status_code == 404


def test_train_request_validation(client):
    ds = upload(client).json()
    assert start_training(client, ds, target="nope").status_code == 422
    assert start_training(client, ds, task="magic").status_code == 422
    r = client.post(
        "/models/train", json={"dataset_id": "0" * 32, "target": "x", "task": "regression"}
    )
    assert r.status_code == 404


def test_predict_rejects_unrelated_columns(client, worker):
    _, started = trained(client, worker)
    r = client.post(f"/models/{started['model_id']}/predict", json={"rows": [{"zzz": 1}]})
    assert r.status_code == 422


def test_a_missing_model_file_is_a_clear_409_not_a_500(client, worker, store):
    _, started = trained(client, worker)
    model_id = started["model_id"]
    prefix = attempt_prefix("acme", started["job_id"], 1)
    store.delete(f"{prefix}/model.joblib")
    r = client.post(f"/models/{model_id}/predict", json={"rows": [{"age": 40, "city": "a"}]})
    assert r.status_code == 409 and r.json()["code"] == "missing"


def test_a_huge_body_is_refused_before_authentication(app):
    r = TestClient(app).post(
        "/datasets",
        content=b"",
        headers={
            "content-type": "multipart/form-data; boundary=x",
            "content-length": str(api.MAX_UPLOAD_BYTES * 3),
        },
    )
    assert r.status_code == 413  # not 401: it never got as far as reading the body


@pytest.mark.parametrize(
    "value", ["inf", "-inf", "Infinity", "nan", {"a": 1}, [1, 2], "not a number"]
)
def test_predict_never_answers_500_for_odd_numeric_values(client, worker, value):
    _, started = trained(client, worker)
    r = client.post(
        f"/models/{started['model_id']}/predict", json={"rows": [{"age": value, "city": "a"}]}
    )
    assert r.status_code in (200, 422), r.text  # imputed or refused, never a 500


@pytest.mark.parametrize("bad", ["../../etc/passwd", "..%2F..%2Fx", "ABC", "g" * 32])
def test_ids_cannot_escape_storage(client, bad):
    assert client.get(f"/models/{bad}").status_code == 404
    assert client.get(f"/datasets/{bad}").status_code == 404
    r = client.post(f"/models/{bad}/predict", json={"rows": [{"age": 1}]})
    assert r.status_code == 404
    r = client.post("/models/train", json={"dataset_id": bad, "target": "x", "task": "regression"})
    assert r.status_code == 404


# ---- tenant isolation and integrity -----------------------------------------------


def test_another_tenant_cannot_see_use_or_cancel_anything(client, other_client, worker):
    ds, started = trained(client, worker)
    job_id, model_id = started["job_id"], started["model_id"]
    queued = start_training(client, ds).json()  # a second, still-queued job

    # Everything below is a request from tenant "globex" for tenant "acme"'s resources.
    assert other_client.get(f"/datasets/{ds['dataset_id']}").status_code == 404
    assert start_training(other_client, ds).status_code == 404
    assert other_client.get(f"/jobs/{job_id}").status_code == 404
    assert other_client.post(f"/jobs/{queued['job_id']}/cancel").status_code == 404
    assert other_client.get(f"/models/{model_id}").status_code == 404
    r = other_client.post(f"/models/{model_id}/predict", json={"rows": [{"age": 40, "city": "a"}]})
    assert r.status_code == 404

    # ...and the owner is unaffected (the cancel above did not happen).
    assert client.get(f"/jobs/{queued['job_id']}").json()["status"] == "todo"
    assert client.get(f"/models/{model_id}").status_code == 200


def test_tenants_get_separate_storage_prefixes(client, other_client, store):
    mine = upload(client).json()
    theirs = upload(other_client).json()
    assert store.backend.exists(f"tenants/acme/datasets/{mine['dataset_id']}/data.parquet")
    assert store.backend.exists(f"tenants/{OTHER}/datasets/{theirs['dataset_id']}/data.parquet")


def test_a_tampered_model_file_is_refused_and_never_loaded(
    client, worker, storage_root, monkeypatch
):
    _, started = trained(client, worker)
    job_id, model_id = started["job_id"], started["model_id"]
    path = storage_root / attempt_prefix("acme", job_id, 1) / "model.joblib"
    path.write_bytes(path.read_bytes() + b"payload")  # attacker modifies the artifact

    def must_not_run(*a, **k):
        raise AssertionError("joblib.load was called on an unverified artifact")

    monkeypatch.setattr(api.joblib, "load", must_not_run)
    r = client.post(f"/models/{model_id}/predict", json={"rows": [{"age": 40, "city": "a"}]})
    assert r.status_code == 500 and "integrity" in r.json()["detail"]


def test_a_tampered_dataset_fails_training_without_retries(client, worker, storage_root):
    ds = upload(client).json()
    path = storage_root / f"tenants/acme/datasets/{ds['dataset_id']}/data.parquet"
    path.write_bytes(path.read_bytes()[:-8] + b"XXXXXXXX")
    job_id = start_training(client, ds).json()["job_id"]
    worker.run_once()
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed" and job["attempts"] == 1
    assert "verification" in job["error"]


# ---- experiments (Phase 5C) -------------------------------------------------------


def test_training_records_an_experiment_with_every_candidate(client, worker):
    ds = upload(client).json()
    model_id = start_training(client, ds).json()["model_id"]
    worker.run_once()

    model = client.get(f"/models/{model_id}").json()
    assert model["gate"]["passed"] and model["algorithm"] != "baseline"

    exp = client.get(f"/models/{model_id}/experiment")
    assert exp.status_code == 200, exp.text
    exp = exp.json()
    assert exp["winner"] == model["algorithm"] and exp["gate_passed"]
    assert exp["seed"] == 42 and exp["primary_metric"] == "mae"
    assert exp["task_spec"]["target"] == "spend"
    by_id = {c["algorithm"]: c for c in exp["candidates"]}
    assert {"baseline", "linear", "lightgbm"} <= set(by_id)
    assert by_id[model["algorithm"]]["selected"]
    assert exp["candidates"][0]["selected"]  # the chosen model is listed first
    assert exp["test_metrics"]["mae"] < exp["baseline_test_metrics"]["mae"]


def test_train_with_a_task_spec(client, worker):
    ds = upload(client).json()
    r = client.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"],
              "task_spec": {"task": "regression", "target": "spend"}},
    )  # fmt: skip
    assert r.status_code == 202, r.text
    worker.run_once()
    meta = client.get(f"/models/{r.json()['model_id']}").json()
    assert meta["task_type"] == "regression" and meta["task_spec"]["source"] == "form"


def test_an_invalid_task_spec_is_refused_with_the_issues(client):
    ds = upload(client).json()
    r = client.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"],
              "task_spec": {"task": "regression", "target": "nope"}},
    )  # fmt: skip
    assert r.status_code == 422
    assert r.json()["detail"][0]["code"] == "missing_column"


def test_train_request_needs_exactly_one_form(client):
    ds = upload(client).json()["dataset_id"]
    both = {"dataset_id": ds, "target": "spend", "task": "regression",
            "task_spec": {"task": "regression", "target": "spend"}}  # fmt: skip
    assert client.post("/models/train", json=both).status_code == 422
    assert client.post("/models/train", json={"dataset_id": ds}).status_code == 422


def test_another_tenant_cannot_read_an_experiment(client, other_client, worker):
    ds = upload(client).json()
    model_id = start_training(client, ds).json()["model_id"]
    worker.run_once()
    assert other_client.get(f"/models/{model_id}/experiment").status_code == 404
