"""Per-tenant job limits: one busy tenant must not starve the others."""

import io
import threading

import psycopg
import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from studio.auth import AuthRepo
from studio.worker.queue import Queue
from tests.conftest import make_tenant
from tests.test_train import make_df


def enqueue(queue: Queue, tenant: str, n: int = 1) -> list[int]:
    return [queue.enqueue("sleep", {}, tenant_id=tenant) for _ in range(n)]


def tenant_of(queue: Queue, job: dict) -> str:
    return queue.get_job(job["id"])["tenant_id"]


# ---- concurrency limit ------------------------------------------------------------


def test_a_tenant_at_its_limit_is_skipped_so_others_get_the_worker(auth: AuthRepo, queue: Queue):
    make_tenant(auth, "busy", max_concurrent_jobs=1)
    make_tenant(auth, "quiet", max_concurrent_jobs=1)
    busy = enqueue(queue, "busy", 3)
    quiet = enqueue(queue, "quiet", 1)  # newest job, behind busy's whole backlog

    first = queue.claim("w1")
    assert first["id"] == busy[0]
    second = queue.claim("w2")  # busy is at its limit: skip busy[1], busy[2]
    assert second["id"] == quiet[0]
    assert queue.claim("w3") is None  # both tenants at their limit; backlog waits


def test_finishing_a_job_frees_the_tenants_next_slot(auth: AuthRepo, queue: Queue):
    make_tenant(auth, "busy", max_concurrent_jobs=1)
    a, b = enqueue(queue, "busy", 2)
    job = queue.claim("w")
    assert job["id"] == a and queue.claim("w") is None
    assert queue.complete(a, job["attempts"], "tenants/busy/x") is True
    assert queue.claim("w")["id"] == b


@pytest.mark.parametrize("how", ["fail", "cancel", "stall"])
def test_every_way_a_job_stops_running_releases_its_slot(auth: AuthRepo, queue: Queue, how):
    make_tenant(auth, "busy", max_concurrent_jobs=1)
    a, b = enqueue(queue, "busy", 2)
    job = queue.claim("w")
    assert queue.claim("w2") is None
    if how == "fail":
        assert queue.fail(a, job["attempts"], "boom", retryable=False) == "failed"
    elif how == "cancel":
        assert queue.mark_cancelled(a, job["attempts"]) is True
    else:
        with psycopg.connect(queue.dsn, autocommit=True) as conn:
            conn.execute(
                "UPDATE jobs SET heartbeat = now() - interval '1 hour' WHERE id = %s", (a,)
            )
        queue.requeue_stalled(30)
    assert queue.claim("w2") is not None


def test_a_tenant_without_a_limit_is_not_throttled(auth: AuthRepo, queue: Queue):
    make_tenant(auth, "free")  # NULL limits
    ids = enqueue(queue, "free", 5)
    assert [queue.claim(f"w{i}")["id"] for i in range(5)] == ids


def test_limits_are_per_tenant_not_global(auth: AuthRepo, queue: Queue):
    make_tenant(auth, "a", max_concurrent_jobs=2)
    make_tenant(auth, "b", max_concurrent_jobs=2)
    enqueue(queue, "a", 5)
    enqueue(queue, "b", 5)
    claimed = [queue.claim(f"w{i}") for i in range(6)]
    counts = {t: sum(tenant_of(queue, j) == t for j in claimed if j) for t in ("a", "b")}
    assert counts == {"a": 2, "b": 2} and claimed[4] is None


def test_the_limit_holds_exactly_when_many_workers_claim_at_once(auth: AuthRepo, queue: Queue):
    make_tenant(auth, "busy", max_concurrent_jobs=2)
    enqueue(queue, "busy", 20)
    got: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(10)

    def grab(i: int):
        barrier.wait()
        for _ in range(3):
            job = queue.claim(f"w{i}")
            if job:
                with lock:
                    got.append(job["id"])

    threads = [threading.Thread(target=grab, args=(i,)) for i in range(10)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(got) == 2 and len(set(got)) == 2  # never 3, never a duplicate
    with psycopg.connect(queue.dsn) as conn:
        doing = conn.execute("SELECT count(*) FROM jobs WHERE status = 'doing'").fetchone()[0]
    assert doing == 2


def test_other_tenants_are_not_blocked_by_a_races_on_a_limited_one(auth: AuthRepo, queue: Queue):
    make_tenant(auth, "busy", max_concurrent_jobs=1)
    make_tenant(auth, "quiet")
    enqueue(queue, "busy", 10)
    quiet = enqueue(queue, "quiet", 3)
    results: list[int] = []

    def grab(i: int):
        for _ in range(2):
            job = queue.claim(f"w{i}")
            if job:
                results.append(job["id"])

    threads = [threading.Thread(target=grab, args=(i,)) for i in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert set(quiet) <= set(results)  # all of quiet's jobs ran despite busy's backlog
    busy_running = [j for j in results if j not in quiet]
    assert len(busy_running) == 1


def test_jobs_keep_fifo_order_within_a_tenant_with_a_limit(auth: AuthRepo, queue: Queue):
    make_tenant(auth, "t", max_concurrent_jobs=1)
    ids = enqueue(queue, "t", 3)
    order = []
    for _ in range(3):
        job = queue.claim("w")
        order.append(job["id"])
        queue.complete(job["id"], job["attempts"], "tenants/t/x")
    assert order == ids


def test_a_job_for_an_unknown_tenant_cannot_be_queued(queue: Queue):
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        queue.enqueue("sleep", {}, tenant_id="nobody")


def test_the_tenant_is_read_from_the_column_not_the_payload(auth: AuthRepo, queue: Queue):
    """A payload claiming another tenant must not change who owns the job."""
    make_tenant(auth, "acme")
    job_id = queue.enqueue("sleep", {"tenant_id": "globex"}, tenant_id="acme")
    assert queue.get_job(job_id)["tenant_id"] == "acme"
    assert queue.claim("w")["tenant_id"] == "acme"


# ---- HTTP: queued-jobs cap ---------------------------------------------------------


def test_max_queued_jobs_returns_429_for_that_tenant_only(auth: AuthRepo, clean_db, storage_root):
    app = create_app(storage_root, clean_db)
    small = make_tenant(auth, "small", max_queued_jobs=2)
    other = make_tenant(auth, "other", max_queued_jobs=2)
    csv = make_df().to_csv(index=False).encode()
    body = {"target": "spend", "task": "regression"}

    def go(tenant):
        c = TestClient(app, headers=tenant.h)
        ds = c.post("/datasets", files={"file": ("d.csv", io.BytesIO(csv), "text/csv")}).json()
        return c, {**body, "dataset_id": ds["dataset_id"]}

    c, req = go(small)
    first, second = c.post("/models/train", json=req), c.post("/models/train", json=req)
    assert first.status_code == second.status_code == 202
    blocked = c.post("/models/train", json=req)
    assert blocked.status_code == 429 and "too many jobs" in blocked.json()["detail"]

    # another tenant is unaffected
    oc, oreq = go(other)
    assert oc.post("/models/train", json=oreq).status_code == 202

    # cancelling frees capacity again
    c.post(f"/jobs/{first.json()['job_id']}/cancel")
    assert c.post("/models/train", json=req).status_code == 202
