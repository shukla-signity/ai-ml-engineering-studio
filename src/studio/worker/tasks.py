"""Task handlers. They run inside the child process, never inside the worker.

Each handler gets the job payload and a TaskContext, and writes everything it
produces into ctx.out_dir (attempt-scoped). It does not decide whether the
result "counts": the worker does that with a compare-and-set in the database.
"""

import io
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import joblib

from studio.datasets import DatasetRepo, read_dataset, read_dataset_frame
from studio.ml.train import TrainingError, train_model
from studio.quality import build_report
from studio.storage.base import IntegrityError, ObjectNotFound, StoredObject
from studio.storage.objects import ObjectStore
from studio.worker.queue import Queue


class PermanentTaskError(Exception):
    """Retrying would give the same result (bad input). The job fails immediately."""


def job_tenant(job: dict[str, Any]) -> str:
    """The tenant that owns a job: the jobs.tenant_id column, the single source of truth."""
    return job["tenant_id"]


@dataclass
class TaskContext:
    queue: Queue
    store: ObjectStore
    datasets: DatasetRepo
    job_id: int
    attempt: int
    tenant_id: str
    prefix: str  # attempt-scoped storage prefix; everything a task writes goes below it

    def progress(self, percent: int, message: str) -> None:
        self.queue.set_progress(self.job_id, self.attempt, percent, message)

    def save(self, name: str, data: bytes) -> StoredObject:
        return self.store.put(f"{self.prefix}/{name}", data)


def train_task(payload: dict[str, Any], ctx: TaskContext) -> None:
    ctx.progress(5, "loading dataset")
    row = ctx.datasets.get(ctx.tenant_id, payload["dataset_id"])
    if row is None:
        raise PermanentTaskError("dataset not found")
    try:
        df = read_dataset(ctx.store, row["object_key"])
    except (IntegrityError, ObjectNotFound) as exc:
        # Retrying would read the same bad bytes.
        raise PermanentTaskError(f"dataset file failed verification: {exc}") from exc

    ctx.progress(20, "training model")
    try:
        pipe, info = train_model(df, payload["target"], payload["task"])
    except TrainingError as exc:
        raise PermanentTaskError(str(exc)) from exc

    ctx.progress(90, "saving model")
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    ctx.save("model.joblib", buf.getvalue())
    meta = {"dataset_id": payload["dataset_id"], **info}
    ctx.save("meta.json", json.dumps(meta).encode())  # last: it marks the attempt complete


def quality_task(payload: dict[str, Any], ctx: TaskContext) -> None:
    """Build the dataset quality report and store it. payload: dataset_id, target, task
    (target and task are both null for the report that needs no target).

    The report is a pure function of the (immutable) dataset and the thresholds, so it is
    written straight to the database: a retried or late attempt writes the same thing.
    """
    ctx.progress(5, "loading dataset")
    row = ctx.datasets.get(ctx.tenant_id, payload["dataset_id"])
    if row is None:
        raise PermanentTaskError("dataset not found")
    try:
        df = read_dataset_frame(ctx.store, row["object_key"])
    except (IntegrityError, ObjectNotFound) as exc:
        raise PermanentTaskError(f"dataset file failed verification: {exc}") from exc

    ctx.progress(30, "checking data quality")
    target, task = payload.get("target"), payload.get("task")
    try:
        report = build_report(df, target, task)
    except ValueError as exc:  # bad target/task for this dataset: retrying can't help
        raise PermanentTaskError(str(exc)) from exc

    ctx.progress(90, "saving report")
    ctx.datasets.save_report(ctx.tenant_id, payload["dataset_id"], target, task, report, ctx.job_id)


def sleep_task(payload: dict[str, Any], ctx: TaskContext) -> None:
    """Diagnostic task for tests and failure demos.

    payload: seconds (float), fail_until_attempt (int): fail transiently while
    attempt < N, permanent_fail (bool).
    """
    if payload.get("permanent_fail"):
        raise PermanentTaskError("permanent failure requested")
    if ctx.attempt < payload.get("fail_until_attempt", 0):
        raise RuntimeError(f"transient failure on attempt {ctx.attempt}")
    seconds = float(payload.get("seconds", 0))
    steps = max(int(seconds * 5), 1)
    for i in range(steps):
        ctx.progress(int(100 * i / steps), f"sleeping {i + 1}/{steps}")
        time.sleep(seconds / steps)
    ctx.save("result.txt", f"slept {seconds}s on attempt {ctx.attempt}".encode())


TASKS: dict[str, Callable[[dict[str, Any], TaskContext], None]] = {
    "train": train_task,
    "quality": quality_task,
    "sleep": sleep_task,
}
