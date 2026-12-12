"""Child process: runs exactly one attempt of one job.

    python -m studio.worker.child --job-id N --attempt K

Exit codes: 0 success, 2 permanent failure (don't retry), anything else
transient. A watchdog thread exits the child if its parent worker disappears
(for example kill -9), so an orphan can't keep burning CPU.
"""

import argparse
import os
import sys
import threading
import time
import traceback

from studio.config import get_settings
from studio.datasets import DatasetRepo
from studio.storage.factory import build_store
from studio.storage.keys import attempt_prefix
from studio.worker.queue import Queue
from studio.worker.tasks import TASKS, PermanentTaskError, TaskContext, job_tenant

EXIT_OK, EXIT_TRANSIENT, EXIT_PERMANENT, EXIT_ORPHANED = 0, 1, 2, 3


def _watch_parent(parent_pid: int) -> None:
    while True:
        if os.getppid() != parent_pid:
            os._exit(EXIT_ORPHANED)
        time.sleep(0.5)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", type=int, required=True)
    ap.add_argument("--attempt", type=int, required=True)
    args = ap.parse_args(argv)

    threading.Thread(target=_watch_parent, args=(os.getppid(),), daemon=True).start()

    settings = get_settings()
    queue = Queue(settings.database_url)
    store = build_store(settings)
    job = queue.get_job(args.job_id)
    if job is None:
        print(f"job {args.job_id} not found", file=sys.stderr)
        return EXIT_PERMANENT

    tenant = job_tenant(job["payload"], settings.default_tenant)
    prefix = attempt_prefix(tenant, args.job_id, args.attempt)
    ctx = TaskContext(
        queue, store, DatasetRepo(settings.database_url), args.job_id, args.attempt, tenant, prefix
    )
    try:
        TASKS[job["task_name"]](job["payload"], ctx)
    except PermanentTaskError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_PERMANENT
    except Exception:
        traceback.print_exc()
        return EXIT_TRANSIENT
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
