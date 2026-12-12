"""Task handlers. They run inside the child process, never inside the worker.

Each handler gets the job payload and a TaskContext, and writes everything it
produces into ctx.out_dir (attempt-scoped). It does not decide whether the
result "counts": the worker does that with a compare-and-set in the database.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from studio.ml.train import TrainingError, train_model
from studio.storage.local import LocalStore
from studio.worker.queue import Queue


class PermanentTaskError(Exception):
    """Retrying would give the same result (bad input). The job fails immediately."""


@dataclass
class TaskContext:
    queue: Queue
    store: LocalStore
    job_id: int
    attempt: int
    out_dir: Path

    def progress(self, percent: int, message: str) -> None:
        self.queue.set_progress(self.job_id, self.attempt, percent, message)


def train_task(payload: dict[str, Any], ctx: TaskContext) -> None:
    ctx.progress(5, "loading dataset")
    csv = ctx.store.path("datasets", payload["dataset_id"], "data.csv")
    df = pd.read_csv(csv)

    ctx.progress(20, "training model")
    try:
        pipe, info = train_model(df, payload["target"], payload["task"])
    except TrainingError as exc:
        raise PermanentTaskError(str(exc)) from exc

    ctx.progress(90, "saving model")
    joblib.dump(pipe, ctx.out_dir / "model.joblib")
    meta = {"dataset_id": payload["dataset_id"], **info}
    (ctx.out_dir / "meta.json").write_text(json.dumps(meta))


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
    (ctx.out_dir / "result.txt").write_text(f"slept {seconds}s on attempt {ctx.attempt}")


TASKS: dict[str, Callable[[dict[str, Any], TaskContext], None]] = {
    "train": train_task,
    "sleep": sleep_task,
}
