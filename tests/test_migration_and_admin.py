"""The 0003 migration on a database that already has data, and the operator CLI."""

import json

import psycopg
import pytest

from studio import admin, db
from studio.auth import AuthRepo
from tests.conftest import with_dbname

MIG_DB = "studio_migtest"


@pytest.fixture
def legacy_db(database_url):
    """A fresh database migrated to 0002 only, as Phase 3 left it."""
    admin_url = with_dbname(database_url, "postgres")
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{MIG_DB}" WITH (FORCE)')
        conn.execute(f'CREATE DATABASE "{MIG_DB}"')
    url = with_dbname(database_url, MIG_DB)
    db.upgrade(url, "0002")
    yield url
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{MIG_DB}" WITH (FORCE)')


def test_migration_keeps_existing_data_and_backfills_tenants(legacy_db):
    sha = "a" * 64
    with psycopg.connect(legacy_db, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO objects (key, tenant_id, sha256, size_bytes) VALUES "
            "('tenants/acme/datasets/" + "1" * 32 + "/data.parquet', 'acme', %s, 1)",
            (sha,),
        )
        conn.execute(
            "INSERT INTO datasets (id, tenant_id, name, row_count, profile, object_key) "
            "VALUES (%s, 'acme', 'd', 1, '{}', %s)",
            ("1" * 32, "tenants/acme/datasets/" + "1" * 32 + "/data.parquet"),
        )
        # a Phase 2/3 job: tenant only inside the payload; and an old one with none at all
        conn.execute(
            "INSERT INTO jobs (task_name, payload) VALUES "
            "('train', %s::jsonb), ('train', %s::jsonb), ('sleep', '{}')",
            (json.dumps({"tenant_id": "globex"}), json.dumps({"tenant_id": "acme"})),
        )

    db.upgrade(legacy_db)

    with psycopg.connect(legacy_db) as conn:
        tenants = {r[0] for r in conn.execute("SELECT id FROM tenants")}
        assert tenants == {"acme", "globex", "default"}
        jobs = conn.execute("SELECT payload->>'tenant_id', tenant_id FROM jobs ORDER BY id")
        assert jobs.fetchall() == [("globex", "globex"), ("acme", "acme"), (None, "default")]
        assert conn.execute("SELECT count(*) FROM datasets").fetchone()[0] == 1
        # legacy tenants have no limits: their behaviour doesn't change
        limits = conn.execute("SELECT max_concurrent_jobs FROM tenants").fetchall()
        assert all(r[0] is None for r in limits)

    # and the new constraints are live: no dataset or job without a tenant
    with psycopg.connect(legacy_db, autocommit=True) as conn:
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute("INSERT INTO jobs (task_name, tenant_id) VALUES ('x', 'nobody')")


def test_migration_downgrades_and_upgrades_again(legacy_db):
    db.upgrade(legacy_db)
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(db.ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(db.ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db.sqlalchemy_url(legacy_db).replace("%", "%%"))
    command.downgrade(cfg, "0002")
    with psycopg.connect(legacy_db) as conn:
        assert conn.execute("SELECT to_regclass('tenants')").fetchone()[0] is None
    db.upgrade(legacy_db)


# ---- operator CLI -------------------------------------------------------------------


@pytest.fixture
def cli(clean_db, monkeypatch, capsys):
    monkeypatch.setenv("STUDIO_DATABASE_URL", clean_db)

    def run(*argv):
        code = admin.main(list(argv))
        out = capsys.readouterr()
        return code, out.out, out.err

    return run


def test_create_tenant_prints_a_working_owner_key_once(cli, clean_db):
    code, out, _ = cli("create-tenant", "newco", "--email", "boss@newco.example.com")
    assert code == 0
    key = next(line.strip() for line in out.splitlines() if line.strip().startswith("studio_"))
    principal = AuthRepo(clean_db).authenticate(key)
    assert (principal.tenant_id, principal.role) == ("newco", "owner")
    with psycopg.connect(clean_db) as conn:
        row = conn.execute(
            "SELECT max_concurrent_jobs, max_queued_jobs FROM tenants WHERE id = 'newco'"
        ).fetchone()
    assert row == (2, 50)  # the configured defaults
    assert key not in repr(psycopg.connect(clean_db).execute("SELECT * FROM api_keys").fetchall())


def test_create_tenant_rejects_bad_input_without_a_traceback(cli):
    code, _, err = cli("create-tenant", "Bad_Id", "--email", "a@b.example.com")
    assert code == 1 and "tenant id" in err
    code, _, err = cli("create-tenant", "ok", "--email", "nope")
    assert code == 1 and "email" in err
    cli("create-tenant", "dup", "--email", "a@b.example.com")
    code, _, err = cli("create-tenant", "dup", "--email", "c@d.example.com")
    assert code == 1 and "already exists" in err


def test_set_limits(cli, clean_db):
    cli("create-tenant", "newco", "--email", "a@b.example.com")
    assert cli("set-limits", "newco", "--max-concurrent", "7")[0] == 0
    with psycopg.connect(clean_db) as conn:
        row = conn.execute(
            "SELECT max_concurrent_jobs, max_queued_jobs FROM tenants WHERE id = 'newco'"
        ).fetchone()
    assert row == (7, 50)  # only the named limit changed
    assert cli("set-limits", "ghost", "--max-concurrent", "1")[0] == 1
    assert cli("set-limits", "newco", "--max-concurrent", "0")[0] == 1  # DB check rejects 0


def test_0004_adds_reports_to_a_database_that_already_has_datasets(legacy_db):
    db.upgrade(legacy_db, "0003")
    key = "tenants/acme/datasets/" + "1" * 32 + "/data.parquet"
    with psycopg.connect(legacy_db, autocommit=True) as conn:
        conn.execute("INSERT INTO tenants (id, name) VALUES ('acme', 'acme')")
        conn.execute(
            "INSERT INTO objects (key, tenant_id, sha256, size_bytes) VALUES (%s, 'acme', %s, 1)",
            (key, "a" * 64),
        )
        conn.execute(
            "INSERT INTO datasets (id, tenant_id, name, row_count, profile, object_key) "
            "VALUES (%s, 'acme', 'd', 1, '{}', %s)",
            ("1" * 32, key),
        )

    db.upgrade(legacy_db, "0004")

    with psycopg.connect(legacy_db, autocommit=True) as conn:
        assert conn.execute("SELECT count(*) FROM datasets").fetchone()[0] == 1  # kept
        conn.execute("INSERT INTO tenants (id, name) VALUES ('globex', 'globex')")
        with pytest.raises(psycopg.errors.ForeignKeyViolation):  # someone else's dataset
            conn.execute(
                "INSERT INTO dataset_reports (dataset_id, tenant_id, report) "
                "VALUES (%s, 'globex', '{}')",
                ("1" * 32,),
            )
        conn.execute(
            "INSERT INTO dataset_reports (dataset_id, tenant_id, report) VALUES (%s, 'acme', '{}')",
            ("1" * 32,),
        )

    from alembic import command
    from alembic.config import Config

    cfg = Config(str(db.ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(db.ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db.sqlalchemy_url(legacy_db).replace("%", "%%"))
    command.downgrade(cfg, "0003")
    with psycopg.connect(legacy_db) as conn:
        assert conn.execute("SELECT count(*) FROM datasets").fetchone()[0] == 1
        assert conn.execute("SELECT to_regclass('dataset_reports')").fetchone()[0] is None
    command.upgrade(cfg, "head")


def test_0011_refuses_to_run_while_one_email_is_used_in_two_tenants(legacy_db):
    db.upgrade(legacy_db, "0010")
    with psycopg.connect(legacy_db, autocommit=True) as conn:
        for t in ("one", "two"):
            conn.execute("INSERT INTO tenants (id, name) VALUES (%s, %s)", (t, t))
            conn.execute(
                "INSERT INTO users (id, tenant_id, email, role) VALUES (%s, %s, %s, 'owner')",
                (("a" if t == "one" else "b") * 32, t, "Same@Example.com"),
            )
    with pytest.raises(RuntimeError, match="same@example.com in one, two"):
        db.upgrade(legacy_db)
    with psycopg.connect(legacy_db, autocommit=True) as conn:
        conn.execute("DELETE FROM users WHERE tenant_id = 'two'")
    db.upgrade(legacy_db)  # fixed by hand: now it goes through
