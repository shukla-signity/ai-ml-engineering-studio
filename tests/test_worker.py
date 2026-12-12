"""Worker behaviour with real child processes (slower: each child imports sklearn)."""

import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from studio.worker.queue import Queue
from tests.conftest import wait_until


def run_states(queue: Queue, job_id: int) -> list[str]:
    return [r["status"] for r in queue.list_runs(job_id)]


def test_successful_job_writes_attempt_scoped_output(queue, store, worker):
    job_id = queue.enqueue("sleep", {"seconds": 0})
    assert worker.run_once() is True
    job = queue.get_job(job_id)
    assert job["status"] == "done" and job["output_key"] == f"jobs/{job_id}/attempt-1"
    assert (store.resolve_output(job["output_key"]) / "result.txt").exists()
    assert worker.run_once() is False  # queue is empty now


def test_transient_failure_is_retried_and_then_succeeds(queue, worker):
    job_id = queue.enqueue("sleep", {"seconds": 0, "fail_until_attempt": 2})
    worker.run_once()
    assert queue.get_job(job_id)["status"] == "todo"
    worker.run_once()
    job = queue.get_job(job_id)
    assert job["status"] == "done" and job["attempts"] == 2
    assert run_states(queue, job_id) == ["failed", "done"]


def test_permanent_failure_stops_immediately(queue, worker):
    job_id = queue.enqueue("sleep", {"permanent_fail": True})
    worker.run_once()
    job = queue.get_job(job_id)
    assert job["status"] == "failed" and job["attempts"] == 1
    assert job["error"] == "permanent failure requested"


def test_retries_exhaust_to_failed(queue, worker):
    job_id = queue.enqueue("sleep", {"fail_until_attempt": 99}, max_attempts=2)
    worker.run_once()
    worker.run_once()
    job = queue.get_job(job_id)
    assert job["status"] == "failed" and job["attempts"] == 2
    assert "transient failure" in job["error"]


def test_running_job_can_be_cancelled(queue, store, worker):
    job_id = queue.enqueue("sleep", {"seconds": 60})
    t = threading.Thread(target=worker.run_once)
    t.start()
    wait_until(lambda: (queue.get_job(job_id) or {}).get("message"))  # child is running
    started = time.monotonic()
    assert queue.request_cancel(job_id) == "doing"
    t.join(timeout=20)
    assert not t.is_alive()
    assert time.monotonic() - started < 15  # nowhere near the 60 s sleep
    assert queue.get_job(job_id)["status"] == "cancelled"
    assert not store.attempt_dir(job_id, 1).exists()


def start_worker_process(dsn: str, storage: str) -> subprocess.Popen:
    env = {
        **os.environ,
        "STUDIO_DATABASE_URL": dsn,
        "STUDIO_STORAGE_DIR": storage,
        "STUDIO_WORKER_HEARTBEAT_INTERVAL": "0.3",
        "STUDIO_WORKER_STALE_SECONDS": "2",
        "STUDIO_WORKER_SWEEP_INTERVAL": "0.5",
        "STUDIO_WORKER_POLL_INTERVAL": "0.2",
    }
    return subprocess.Popen([sys.executable, "-m", "studio.worker"], env=env)


def test_kill_9_on_worker_mid_job_is_recovered_exactly_once(queue, store):
    """The Phase 2 acceptance test: a worker is killed with SIGKILL mid-job; the job is
    recovered by another worker and completes once, with no duplicate result."""
    job_id = queue.enqueue("sleep", {"seconds": 4})
    first = start_worker_process(queue.dsn, str(store.root))
    second = None
    try:
        wait_until(lambda: (queue.get_job(job_id) or {}).get("message"), timeout=60)
        assert queue.get_job(job_id)["status"] == "doing"
        first.send_signal(signal.SIGKILL)  # no cleanup, no goodbye
        first.wait()

        second = start_worker_process(queue.dsn, str(store.root))
        wait_until(lambda: queue.get_job(job_id)["status"] == "done", timeout=90)

        job = queue.get_job(job_id)
        assert job["attempts"] == 2
        assert run_states(queue, job_id) == ["stalled", "done"]  # exactly one 'done'
        assert job["output_key"] == f"jobs/{job_id}/attempt-2"
        assert (store.resolve_output(job["output_key"]) / "result.txt").exists()
    finally:
        for proc in (first, second):
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def test_sweeper_removes_dead_attempts_leftovers(queue, store, worker):
    job_id = queue.enqueue("sleep", {})
    queue.claim("dead-worker")
    leftover = store.attempt_dir(job_id, 1)
    leftover.mkdir(parents=True)
    (leftover / "partial.bin").write_bytes(b"x")
    from tests.test_queue import age_heartbeat

    age_heartbeat(queue.dsn, job_id)
    worker.sweep()
    assert not leftover.exists()
    assert queue.get_job(job_id)["status"] == "todo"


@pytest.mark.parametrize("returncode", [-9])
def test_failure_message_for_killed_child(returncode, tmp_path):
    from studio.worker.worker import Worker

    msg = Worker._failure_message(returncode, tmp_path / "missing.log")
    assert "signal 9" in msg and "out of memory" in msg
