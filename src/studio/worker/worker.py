"""The worker: claims jobs and supervises one child process per job.

The worker never trains anything itself. It owns the job's lease: it keeps the
heartbeat fresh, watches for cancel requests, and turns the child's exit
status into a queue state change. All CPU-heavy work stays in the child, so a
30-minute training can't stall the heartbeat.
"""

import logging
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from studio.storage.keys import attempt_prefix
from studio.storage.objects import ObjectStore
from studio.versions import ModelVersionRepo
from studio.worker.child import EXIT_PERMANENT
from studio.worker.queue import Queue
from studio.worker.tasks import job_tenant

log = logging.getLogger("studio.worker")


class Worker:
    def __init__(
        self,
        queue: Queue,
        store: ObjectStore,
        *,
        child_env: dict[str, str] | None = None,
        worker_id: str | None = None,
        heartbeat_interval: float = 5,
        stale_seconds: float = 30,
        sweep_interval: float = 15,
        poll_interval: float = 1,
        cancel_grace: float = 10,
        scheduler: Callable[[], None] | None = None,
        schedule_interval: float = 0,
    ):
        self.queue, self.store = queue, store
        self.child_env = child_env or {}
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:4]}"
        self.heartbeat_interval = heartbeat_interval
        self.stale_seconds = stale_seconds
        self.sweep_interval = sweep_interval
        self.poll_interval = poll_interval
        self.cancel_grace = cancel_grace
        # Periodic housekeeping run between jobs (e.g. queueing monitor jobs); 0 = never.
        self.scheduler = scheduler
        self.schedule_interval = schedule_interval

    # ---- loops ----------------------------------------------------------

    def run_forever(self, stop: threading.Event) -> None:
        log.info("worker %s started", self.worker_id)
        last_sweep = 0.0
        last_schedule = time.monotonic()  # first run after one interval, not at start-up
        while not stop.is_set():
            if (
                self.scheduler
                and self.schedule_interval > 0
                and time.monotonic() - last_schedule >= self.schedule_interval
            ):
                last_schedule = time.monotonic()
                try:
                    self.scheduler()
                except Exception:
                    log.exception("scheduled housekeeping failed")
            if time.monotonic() - last_sweep >= self.sweep_interval:
                self.sweep()
                last_sweep = time.monotonic()
            if not self.run_once():
                stop.wait(self.poll_interval)
        log.info("worker %s stopped", self.worker_id)

    def sweep(self) -> None:
        """Requeue jobs whose worker died, and delete the dead attempts' leftovers."""
        for job_id, attempt in self.queue.requeue_stalled(self.stale_seconds):
            log.warning("job %s attempt %s stalled; requeued or failed", job_id, attempt)
            job = self.queue.get_job(job_id)
            if job:
                tenant = job_tenant(job)
                self._cleanup(attempt_prefix(tenant, job_id, attempt))

    def _cleanup(self, prefix: str) -> None:
        """Remove an abandoned attempt's output. Failure to clean up is logged, never fatal."""
        try:
            self.store.delete_prefix(prefix)
        except Exception:
            log.exception("could not clean up %s", prefix)

    def run_once(self) -> bool:
        """Claim and fully process one job. Returns False if the queue was empty."""
        job = self.queue.claim(self.worker_id)
        if job is None:
            return False
        try:
            self._process(job)
        except Exception:
            # Leave the job 'doing': the sweeper will requeue it when the heartbeat goes stale.
            log.exception("worker error while processing job %s", job["id"])
        return True

    # ---- one job --------------------------------------------------------

    def _child_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["STUDIO_DATABASE_URL"] = self.queue.dsn
        env.update(self.child_env)
        return env

    def _process(self, job: dict[str, Any]) -> None:
        job_id, attempt = job["id"], job["attempts"]
        tenant = job_tenant(job)
        prefix = attempt_prefix(tenant, job_id, attempt)
        log.info("job %s attempt %s/%s started", job_id, attempt, job["max_attempts"])

        # The child's console output goes to local scratch space, never into storage.
        with tempfile.TemporaryDirectory(prefix=f"job{job_id}-") as scratch:
            log_path = Path(scratch) / "child.log"
            with open(log_path, "wb") as logfile:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "studio.worker.child",
                        "--job-id",
                        str(job_id),
                        "--attempt",
                        str(attempt),
                    ],
                    env=self._child_env(),
                    stdout=logfile,
                    stderr=subprocess.STDOUT,
                )
                outcome = self._supervise(job_id, attempt, proc)
            message = self._failure_message(proc.returncode, log_path) if proc.returncode else ""

        if outcome == "lost":
            # Someone else owns the job now; touch nothing in the database.
            self._cleanup(prefix)
            return
        if outcome == "cancelled":
            self.queue.mark_cancelled(job_id, attempt)
            self._cleanup(prefix)
            return

        rc = proc.returncode
        if rc == 0:
            if self.queue.complete(job_id, attempt, prefix):
                log.info("job %s attempt %s done", job_id, attempt)
                if job["task_name"] == "train":
                    self._register_version(tenant)
            else:
                log.warning("job %s attempt %s finished late; result discarded", job_id, attempt)
                self._cleanup(prefix)
            return

        new_status = self.queue.fail(job_id, attempt, message, retryable=rc != EXIT_PERMANENT)
        log.warning("job %s attempt %s failed (%s) -> %s", job_id, attempt, message, new_status)
        self._cleanup(prefix)

    def _register_version(self, tenant: str) -> None:
        """Make the finished model a version of its name. Never fatal: the API registers any
        finished run it finds the next time models are read, so a miss here only delays it."""
        try:
            ModelVersionRepo(self.queue.dsn).sync(tenant)
        except Exception:
            log.exception("could not register a model version for tenant %s", tenant)

    def _supervise(self, job_id: int, attempt: int, proc: subprocess.Popen) -> str:
        """Heartbeat and watch for cancel until the child exits. Returns
        'exited', 'cancelled' or 'lost' (lease taken away)."""
        next_beat = 0.0
        terminated_at: float | None = None
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if now >= next_beat:
                    next_beat = now + self.heartbeat_interval
                    flag = self.queue.heartbeat(job_id, attempt, self.worker_id)
                    if flag is None:
                        self._kill(proc)
                        return "lost"
                    if flag and terminated_at is None:
                        proc.terminate()
                        terminated_at = now
                if terminated_at is not None and now - terminated_at > self.cancel_grace:
                    proc.kill()
                time.sleep(0.1)
        except BaseException:
            # A failed heartbeat (the database dropped, say) must not leave the child running:
            # the sweeper would requeue the job and the work would run twice, side by side.
            if proc.poll() is None:
                self._kill(proc)
            raise
        return "cancelled" if terminated_at is not None else "exited"

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        proc.kill()
        proc.wait()

    @staticmethod
    def _failure_message(returncode: int, log_path: Path) -> str:
        if returncode < 0:
            sig = -returncode
            hint = " (possibly out of memory)" if sig == 9 else ""
            return f"child killed by signal {sig}{hint}"
        try:
            lines = [ln for ln in log_path.read_text(errors="replace").splitlines() if ln.strip()]
        except OSError:
            lines = []
        return (lines[-1] if lines else f"child exited with code {returncode}")[:500]
