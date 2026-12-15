"""Run a worker: python -m studio.worker"""

import logging
import signal
import threading

from studio.config import get_settings
from studio.monitoring import MonitoringRepo, schedule_monitoring
from studio.storage.factory import build_store
from studio.worker.queue import Queue
from studio.worker.worker import Worker


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    s = get_settings()
    queue = Queue(s.database_url)
    repo = MonitoringRepo(s.database_url)
    worker = Worker(
        queue,
        build_store(s),
        child_env={"STUDIO_DATABASE_URL": s.database_url, "STUDIO_STORAGE_DIR": s.storage_dir},
        heartbeat_interval=s.worker_heartbeat_interval,
        stale_seconds=s.worker_stale_seconds,
        sweep_interval=s.worker_sweep_interval,
        poll_interval=s.worker_poll_interval,
        cancel_grace=s.worker_cancel_grace,
        scheduler=lambda: schedule_monitoring(repo, queue, s),
        schedule_interval=s.monitor_interval_s,
    )
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())  # finish the current job, then exit
    worker.run_forever(stop)


if __name__ == "__main__":
    main()
