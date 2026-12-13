"""Quality reports end to end: upload queues a job, a worker builds the report, the API
serves it, and it stays inside its tenant."""

import io

import psycopg
import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from studio.datasets import DatasetRepo
from studio.worker.queue import Queue
from tests.conftest import make_tenant
from tests.test_train import make_df

NIL = "0" * 32


@pytest.fixture
def app(clean_db, storage_root):
    return create_app(storage_root, clean_db)


@pytest.fixture
def me(auth):
    return make_tenant(auth, "acme")


@pytest.fixture
def client(app, me):
    return TestClient(app, headers=me.h)


def upload(client, df=None):
    data = (df if df is not None else make_df()).to_csv(index=False).encode()
    r = client.post("/datasets", files={"file": ("d.csv", io.BytesIO(data), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()


def run_all(worker) -> int:
    n = 0
    while worker.run_once():
        n += 1
    return n


def report_url(ds, **params):
    q = "&".join(f"{k}={v}" for k, v in params.items())
    return f"/datasets/{ds['dataset_id']}/report" + (f"?{q}" if q else "")


# ---- the upload-time report ------------------------------------------------------------


def test_upload_queues_a_quality_job_and_the_report_appears_when_it_runs(client, worker):
    ds = upload(client)
    pending = client.get(report_url(ds))
    assert pending.status_code == 202
    assert pending.json()["status"] == "pending" and pending.json()["job_id"]

    assert worker.run_once() is True
    r = client.get(report_url(ds))
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready" and body["dataset_id"] == ds["dataset_id"]
    report = body["report"]
    assert report["scope"] == "dataset" and report["target"] is None
    assert report["rows"] == ds["rows"]
    assert report["errors"] == [] and report["summary"]["suitable"] is True
    assert {c["id"] for c in report["checks"]} >= {"row_count", "duplicate_rows", "missing_values"}


def test_the_quality_job_is_visible_as_a_normal_job(client, worker):
    ds = upload(client)
    job_id = client.get(report_url(ds)).json()["job_id"]
    assert client.get(f"/jobs/{job_id}").json()["task"] == "quality"
    worker.run_once()
    assert client.get(f"/jobs/{job_id}").json()["status"] == "done"


def test_upload_can_skip_the_report_and_it_can_still_be_requested(
    me, worker, clean_db, storage_root, monkeypatch
):
    monkeypatch.setenv("STUDIO_QUALITY_ON_UPLOAD", "false")  # read when the app is built
    client = TestClient(create_app(storage_root, clean_db), headers=me.h)
    ds = upload(client)
    assert worker.run_once() is False  # nothing was queued
    missing = client.get(report_url(ds))
    assert missing.status_code == 404 and "analyze" in missing.json()["detail"]
    assert client.post(f"/datasets/{ds['dataset_id']}/analyze").status_code == 202  # no body
    worker.run_once()
    assert client.get(report_url(ds)).json()["status"] == "ready"


def test_a_failed_queueing_does_not_fail_the_upload(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("queue down")

    monkeypatch.setattr(Queue, "enqueue", boom)
    ds = upload(client)  # asserts 201
    assert client.get(f"/datasets/{ds['dataset_id']}").status_code == 200


# ---- analyze for a target and task -------------------------------------------------------


def test_analyze_with_a_target_builds_a_goal_specific_report(client, worker):
    ds = upload(client)
    run_all(worker)
    r = client.post(
        f"/datasets/{ds['dataset_id']}/analyze", json={"target": "spend", "task": "regression"}
    )
    assert r.status_code == 202 and r.json()["status"] == "todo"
    url = report_url(ds, target="spend", task="regression")
    assert client.get(url).status_code == 202
    run_all(worker)

    body = client.get(url).json()
    report = body["report"]
    assert body["status"] == "ready" and report["scope"] == "dataset+target"
    assert report["target"] == "spend" and report["task"] == "regression"
    assert {"target_values", "leakage_risk", "usable_features"} <= {
        c["id"] for c in report["checks"]
    }
    assert report["excluded_columns"] == {}  # make_df is a clean dataset
    # both reports exist side by side
    assert client.get(report_url(ds)).json()["report"]["scope"] == "dataset"


def test_asking_again_while_the_report_is_being_built_returns_the_same_job(client, worker):
    ds = upload(client)
    url = f"/datasets/{ds['dataset_id']}/analyze"
    body = {"target": "spend", "task": "regression"}
    first = client.post(url, json=body).json()
    again = client.post(url, json=body).json()
    other = client.post(url, json={"target": "age", "task": "regression"}).json()
    assert again["job_id"] == first["job_id"]
    assert other["job_id"] != first["job_id"]
    run_all(worker)
    rerun = client.post(url, json=body).json()  # finished: a new run is allowed
    assert rerun["job_id"] != first["job_id"]


def test_reanalysing_replaces_the_stored_report(client, worker, clean_db):
    ds = upload(client)
    run_all(worker)
    client.post(f"/datasets/{ds['dataset_id']}/analyze")
    run_all(worker)
    with psycopg.connect(clean_db) as conn:
        n = conn.execute("SELECT count(*) FROM dataset_reports").fetchone()[0]
    assert n == 1


@pytest.mark.parametrize(
    "body",
    [
        {"target": "spend"},
        {"task": "regression"},
        {"target": "spend", "task": "forecasting"},
        {"target": "no_such_column", "task": "regression"},
    ],
)
def test_analyze_validates_its_input(client, body):
    ds = upload(client)
    r = client.post(f"/datasets/{ds['dataset_id']}/analyze", json=body)
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("params", [{"target": "spend"}, {"task": "regression"}, {"task": "nope"}])
def test_report_query_needs_both_or_neither(client, params):
    ds = upload(client)
    assert client.get(report_url(ds, **params)).status_code == 422


def test_report_of_an_unknown_dataset_is_404(client):
    assert client.get(f"/datasets/{NIL}/report").status_code == 404
    assert client.post(f"/datasets/{NIL}/analyze").status_code == 404
    assert client.get("/datasets/not-an-id/report").status_code == 404


def test_a_report_that_was_never_asked_for_is_404_not_pending(client, worker):
    ds = upload(client)
    run_all(worker)
    r = client.get(report_url(ds, target="spend", task="regression"))
    assert r.status_code == 404


def test_a_tampered_dataset_makes_the_report_job_fail_without_retries(client, worker, storage_root):
    ds = upload(client)
    path = storage_root / f"tenants/acme/datasets/{ds['dataset_id']}/data.parquet"
    path.write_bytes(path.read_bytes()[:-8] + b"XXXXXXXX")
    worker.run_once()
    r = client.get(report_url(ds))
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "failed" and "verification" in body["error"]
    job = client.get(f"/jobs/{body['job_id']}").json()
    assert job["status"] == "failed" and job["attempts"] == 1


def test_a_report_with_a_bad_target_is_a_permanent_failure(client, worker, me):
    """Normally the API refuses this, but a job can still carry a stale target."""
    ds = upload(client)
    run_all(worker)
    queue = Queue(worker.queue.dsn)
    payload = {"dataset_id": ds["dataset_id"], "target": "gone", "task": "regression"}
    job_id = queue.enqueue("quality", payload, tenant_id="acme")
    worker.run_once()
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed" and job["attempts"] == 1


def test_training_still_works_after_the_report(client, worker):
    ds = upload(client)
    run_all(worker)
    r = client.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression"},
    )
    assert r.status_code == 202
    assert worker.run_once() is True
    assert client.get(f"/models/{r.json()['model_id']}").status_code == 200


# ---- limits ----------------------------------------------------------------------------------


def test_uploads_do_not_use_up_the_training_queue_limit(app, auth, worker):
    t = make_tenant(auth, "acme", max_queued_jobs=1)
    c = TestClient(app, headers=t.h)
    ds = upload(c)  # a quality job is now queued
    r = c.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression"},
    )
    assert r.status_code == 202, r.text  # the quality job did not count
    second = c.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression"},
    )
    assert second.status_code == 429  # but real training jobs still do


def test_analyze_respects_the_queue_limit_but_reuses_a_pending_job(app, auth):
    t = make_tenant(auth, "acme", max_queued_jobs=1)
    c = TestClient(app, headers=t.h)
    ds = upload(c)  # quality job queued: 1 active job
    url = f"/datasets/{ds['dataset_id']}/analyze"
    pending = c.get(report_url(ds)).json()["job_id"]
    assert c.post(url).json()["job_id"] == pending  # same request: no new job, so no 429
    r = c.post(url, json={"target": "spend", "task": "regression"})
    assert r.status_code == 429


# ---- isolation and storage ---------------------------------------------------------------------


def test_another_tenants_report_is_invisible(app, auth, worker):
    a = TestClient(app, headers=make_tenant(auth, "acme").h)
    g = TestClient(app, headers=make_tenant(auth, "globex").h)
    ds = upload(a)
    run_all(worker)
    assert a.get(report_url(ds)).status_code == 200
    assert g.get(report_url(ds)).status_code == 404
    assert g.post(f"/datasets/{ds['dataset_id']}/analyze").status_code == 404
    # globex's own upload gets its own report, built from its own data
    theirs = upload(g, make_df(n=60))
    run_all(worker)
    assert g.get(report_url(theirs)).json()["report"]["rows"] == 60
    assert a.get(report_url(ds)).json()["report"]["rows"] == 200


def test_the_database_refuses_a_report_attached_to_another_tenants_dataset(client, auth, clean_db):
    ds = upload(client)
    make_tenant(auth, "globex")
    repo = DatasetRepo(clean_db)
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        repo.save_report("globex", ds["dataset_id"], None, None, {"x": 1})
    repo.save_report("acme", ds["dataset_id"], None, None, {"x": 1})
    assert repo.get_report("acme", ds["dataset_id"], None, None) == {"x": 1}
    # once a report exists, another tenant must not be able to overwrite it either
    with pytest.raises(PermissionError):
        repo.save_report("globex", ds["dataset_id"], None, None, {"x": "stolen"})
    assert repo.get_report("acme", ds["dataset_id"], None, None) == {"x": 1}
    repo.save_report("acme", ds["dataset_id"], None, None, {"x": 2})  # the owner can replace it
    assert repo.get_report("acme", ds["dataset_id"], None, None) == {"x": 2}
    assert repo.get_report("globex", ds["dataset_id"], None, None) is None  # tenant-scoped read


def test_target_and_task_are_stored_together_or_not_at_all(client, clean_db):
    ds = upload(client)
    with psycopg.connect(clean_db, autocommit=True) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO dataset_reports (dataset_id, tenant_id, target, task, report) "
                "VALUES (%s, 'acme', 'spend', '', '{}')",
                (ds["dataset_id"],),
            )


def test_deleting_a_dataset_deletes_its_reports(client, worker, clean_db):
    ds = upload(client)
    run_all(worker)
    with psycopg.connect(clean_db, autocommit=True) as conn:
        conn.execute("DELETE FROM datasets WHERE id = %s", (ds["dataset_id"],))
        assert conn.execute("SELECT count(*) FROM dataset_reports").fetchone()[0] == 0


# ---- task spec validation ----------------------------------------------------------------


def test_validate_taskspec_endpoint(client):
    ds = upload(client)
    url = f"/datasets/{ds['dataset_id']}/taskspec/validate"
    ok = client.post(url, json={"task": "regression", "target": "spend"})
    assert ok.status_code == 200 and ok.json()["valid"] is True
    bad = client.post(url, json={"task": "regression", "target": "city"}).json()
    assert not bad["valid"] and bad["issues"][0]["code"] == "wrong_kind"
    assert client.post(url, json={"task": "binary"}).status_code == 422  # no target or recipe
    assert client.post("/datasets/nope/taskspec/validate", json={"task": "binary", "target": "x"}
                       ).status_code == 404  # fmt: skip
