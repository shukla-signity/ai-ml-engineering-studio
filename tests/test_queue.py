"""Queue behaviour (the guarantees from spikes A-F), tested without real workers."""

import threading

import psycopg

from studio.worker.queue import Queue


def age_heartbeat(dsn: str, job_id: int, seconds: int = 60) -> None:
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(
            "UPDATE jobs SET heartbeat = now() - make_interval(secs => %s) WHERE id = %s",
            (seconds, job_id),
        )


def test_each_job_claimed_exactly_once_under_concurrency(queue: Queue):
    ids = {queue.enqueue("sleep", {}) for _ in range(30)}
    claimed: list[int] = []
    lock = threading.Lock()

    def drain(worker_id: str):
        while (job := queue.claim(worker_id)) is not None:
            with lock:
                claimed.append(job["id"])

    threads = [threading.Thread(target=drain, args=(f"w{i}",)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(claimed) == sorted(ids)  # none missed, none claimed twice


def test_claim_is_fifo_and_empty_queue_returns_none(queue: Queue):
    first, second = queue.enqueue("sleep", {}), queue.enqueue("sleep", {})
    assert queue.claim("w")["id"] == first
    assert queue.claim("w")["id"] == second
    assert queue.claim("w") is None


def test_claim_opens_run_and_leaves_no_open_transaction(queue: Queue):
    job_id = queue.enqueue("sleep", {})
    job = queue.claim("w")
    assert job["attempts"] == 1
    assert [r["status"] for r in queue.list_runs(job_id)] == ["running"]
    with psycopg.connect(queue.dsn) as conn:
        idle = conn.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE state = 'idle in transaction'"
        ).fetchone()[0]
    assert idle == 0  # a running job never holds a DB transaction open


def test_stalled_job_is_requeued_then_claimed_again(queue: Queue):
    job_id = queue.enqueue("sleep", {})
    queue.claim("dead-worker")
    assert queue.requeue_stalled(30) == []  # heartbeat is fresh
    age_heartbeat(queue.dsn, job_id)
    assert queue.requeue_stalled(30) == [(job_id, 1)]
    assert queue.get_job(job_id)["status"] == "todo"
    assert queue.claim("w2")["attempts"] == 2
    assert [r["status"] for r in queue.list_runs(job_id)] == ["stalled", "running"]


def test_stalled_job_fails_after_max_attempts(queue: Queue):
    job_id = queue.enqueue("sleep", {}, max_attempts=1)
    queue.claim("w")
    age_heartbeat(queue.dsn, job_id)
    queue.requeue_stalled(30)
    assert queue.get_job(job_id)["status"] == "failed"


def test_transient_failure_retries_until_max_attempts(queue: Queue):
    job_id = queue.enqueue("sleep", {}, max_attempts=3)
    for attempt in (1, 2):
        assert queue.claim("w")["attempts"] == attempt
        assert queue.fail(job_id, attempt, "boom") == "todo"
    assert queue.claim("w")["attempts"] == 3
    assert queue.fail(job_id, 3, "boom") == "failed"
    job = queue.get_job(job_id)
    assert job["status"] == "failed" and job["error"] == "boom"


def test_permanent_failure_is_not_retried(queue: Queue):
    job_id = queue.enqueue("sleep", {}, max_attempts=3)
    queue.claim("w")
    assert queue.fail(job_id, 1, "bad input", retryable=False) == "failed"
    assert queue.claim("w") is None


def test_late_attempt_cannot_overwrite_newer_result(queue: Queue):
    """Attempt 1 hangs and is swept; attempt 2 succeeds; attempt 1 wakes up."""
    job_id = queue.enqueue("sleep", {})
    queue.claim("w1")
    age_heartbeat(queue.dsn, job_id)
    queue.requeue_stalled(30)
    queue.claim("w2")
    assert queue.complete(job_id, 2, "jobs/1/attempt-2") is True
    assert queue.complete(job_id, 1, "jobs/1/attempt-1") is False  # rejected
    job = queue.get_job(job_id)
    assert job["status"] == "done" and job["output_key"] == "jobs/1/attempt-2"
    assert [r["status"] for r in queue.list_runs(job_id)] == ["discarded", "done"]


def test_heartbeat_reports_cancel_flag_and_lost_lease(queue: Queue):
    job_id = queue.enqueue("sleep", {})
    queue.claim("w1")
    assert queue.heartbeat(job_id, 1, "w1") is False
    assert queue.request_cancel(job_id) == "doing"
    assert queue.heartbeat(job_id, 1, "w1") is True
    age_heartbeat(queue.dsn, job_id)
    queue.requeue_stalled(30)
    assert queue.heartbeat(job_id, 1, "w1") is None  # swept: lease lost


def test_cancel_queued_job_is_immediate_and_finished_job_cannot_be_cancelled(queue: Queue):
    queued = queue.enqueue("sleep", {})
    assert queue.request_cancel(queued) == "cancelled"
    assert queue.claim("w") is None
    assert queue.request_cancel(queued) is None

    done = queue.enqueue("sleep", {})
    queue.claim("w")
    queue.complete(done, 1, "k")
    assert queue.request_cancel(done) is None


def test_progress_is_recorded_on_the_current_run(queue: Queue):
    job_id = queue.enqueue("sleep", {})
    queue.claim("w")
    queue.set_progress(job_id, 1, 40, "halfway")
    job = queue.get_job(job_id)
    assert (job["progress"], job["message"]) == (40, "halfway")
