"""Shared fixtures. Database tests use a separate `studio_test` database that is
created and migrated automatically. If Postgres is unreachable they are skipped
locally, but fail when STUDIO_REQUIRE_DB=1 (set in CI)."""

import os
import time
from urllib.parse import urlsplit

import psycopg
import pytest

from studio import db
from studio.auth import AuthRepo, Principal
from studio.config import get_settings
from studio.storage.local import LocalBackend
from studio.storage.objects import ObjectStore
from studio.storage.registry import ObjectRegistry
from studio.worker.queue import Queue
from studio.worker.worker import Worker

TEST_DB = "studio_test"

# Tests always encrypt with their own master key, never one from the developer's .env, so a
# real key can neither be used nor leak from here. Child worker processes inherit it.
os.environ["STUDIO_SECRETS_KEY"] = "dGVzdC1tYXN0ZXIta2V5LTMyLWJ5dGVzLWxvbmchISE="
for _var in ("STUDIO_SECRETS_OLD_KEYS", "STUDIO_LLM_PLATFORM_DEFAULT_ENABLED"):
    os.environ.pop(_var, None)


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


# Tenants that exist in every test database. 'default' owns internal jobs; the others are
# the tenant ids older tests use directly. Tenants with limits are created by their tests.
BASE_TENANTS = ("default", "acme", "globex")


@pytest.fixture
def clean_db(database_url: str) -> str:
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(
            "TRUNCATE jobs, job_runs, datasets, objects, api_keys, users, tenants, "
            "login_failures, platform_admins, platform_llm_config, platform_audit "
            "RESTART IDENTITY CASCADE"
        )
        for tenant in BASE_TENANTS:
            conn.execute("INSERT INTO tenants (id, name) VALUES (%s, %s)", (tenant, tenant))
    return database_url


@pytest.fixture
def auth(clean_db: str) -> AuthRepo:
    return AuthRepo(clean_db)


class Tenant:
    """A tenant's owner key and a helper to build request headers for any key."""

    def __init__(self, tenant_id: str, owner_key: str, owner: Principal):
        self.id, self.owner_key, self.owner = tenant_id, owner_key, owner

    @staticmethod
    def headers(key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"}

    @property
    def h(self) -> dict[str, str]:
        return self.headers(self.owner_key)


def make_tenant(auth: AuthRepo, tenant_id: str, **limits) -> Tenant:
    """Create a tenant (which already exists for BASE_TENANTS: it is replaced)."""
    with psycopg.connect(auth.dsn, autocommit=True) as conn:
        conn.execute("DELETE FROM tenants WHERE id = %s AND id <> 'default'", (tenant_id,))
    if tenant_id == "default":
        raise ValueError("'default' is created by the clean_db fixture")
    user, key = auth.create_tenant(
        tenant_id,
        tenant_id,
        f"owner@{tenant_id}.example.com",
        limits.get("max_concurrent_jobs"),
        limits.get("max_queued_jobs"),
    )
    principal = auth.authenticate(key.plaintext)
    assert principal and principal.user_id == user["id"]
    return Tenant(tenant_id, key.plaintext, principal)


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
