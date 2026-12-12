"""Shared fixtures. Database tests use a separate `studio_test` database that is
created and migrated automatically. If Postgres is unreachable they are skipped
locally, but fail when STUDIO_REQUIRE_DB=1 (set in CI)."""

import os
import time
from urllib.parse import urlsplit

import psycopg
import pytest

from studio import db
from studio.config import get_settings
from studio.storage.local import LocalBackend
from studio.storage.objects import ObjectStore
from studio.storage.registry import ObjectRegistry
from studio.worker.queue import Queue
from studio.worker.worker import Worker

TEST_DB = "studio_test"


def with_dbname(url: str, name: str) -> str:
    return urlsplit(url)._replace(path=f"/{name}").geturl()


@pytest.fixture(scope="session")
def database_url() -> str:
    base = os.environ.get("STUDIO_TEST_DATABASE_URL") or get_settings().database_url
    try:
        with psycopg.connect(with_dbname(base, "postgres"), autocommit=True) as admin:
            exists = admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,))
            if exists.fetchone() is None:
                admin.execute(f'CREATE DATABASE "{TEST_DB}"')
    except psycopg.OperationalError as exc:
        if os.environ.get("STUDIO_REQUIRE_DB"):
            pytest.fail(f"Postgres required but unreachable: {exc}")
        pytest.skip(f"Postgres not reachable (run `docker compose up -d`): {exc}")
    url = with_dbname(base, TEST_DB)
    db.upgrade(url)
    return url


@pytest.fixture
def clean_db(database_url: str) -> str:
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("TRUNCATE jobs, job_runs, datasets, objects RESTART IDENTITY CASCADE")
    return database_url


@pytest.fixture
def queue(clean_db: str) -> Queue:
    return Queue(clean_db)


@pytest.fixture
def storage_root(tmp_path):
    return tmp_path / "storage"


@pytest.fixture
def backend(storage_root) -> LocalBackend:
    return LocalBackend(storage_root)


@pytest.fixture
def store(backend, clean_db) -> ObjectStore:
    return ObjectStore(backend, ObjectRegistry(clean_db))


@pytest.fixture
def worker(queue, store, storage_root) -> Worker:
    """A worker with short timings so tests run quickly."""
    return Worker(
        queue,
        store,
        child_env={"STUDIO_DATABASE_URL": queue.dsn, "STUDIO_STORAGE_DIR": str(storage_root)},
        worker_id="test-worker",
        heartbeat_interval=0.3,
        stale_seconds=2,
        cancel_grace=2,
    )


def wait_until(predicate, timeout: float = 30, interval: float = 0.1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not met within timeout")
