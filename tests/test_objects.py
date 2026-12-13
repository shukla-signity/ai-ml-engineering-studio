"""ObjectStore = backend + SHA-256 registry in Postgres."""

import psycopg
import pytest

from studio.storage.base import IntegrityError, ObjectNotFound, PresignNotSupported
from studio.storage.keys import InvalidKeyError
from studio.storage.registry import ObjectRegistry

K = "tenants/acme/datasets/d1/data.parquet"


def disk_path(backend, key):
    return backend.root / key


def test_put_records_the_hash_and_get_verifies_it(store):
    obj = store.put(K, b"hello")
    assert store.registry.get(K) == obj
    assert store.get(K) == b"hello"
    assert store.exists(K)


def test_tampering_with_the_file_is_detected_even_when_size_is_unchanged(store, backend):
    store.put(K, b"AAAAAAAA")
    disk_path(backend, K).write_bytes(b"BBBBBBBB")  # same length, different content
    with pytest.raises(IntegrityError):
        store.get(K)


def test_truncation_and_appending_are_detected(store, backend):
    store.put(K, b"original content")
    p = disk_path(backend, K)
    p.write_bytes(b"original")
    with pytest.raises(IntegrityError):
        store.get(K)
    p.write_bytes(b"original content plus extra")
    with pytest.raises(IntegrityError):
        store.get(K)


def test_swapping_in_another_valid_object_is_detected(store, backend):
    k2 = "tenants/acme/datasets/d2/data.parquet"
    store.put(K, b"model for acme")
    store.put(k2, b"something else entirely")
    disk_path(backend, K).write_bytes(disk_path(backend, k2).read_bytes())
    with pytest.raises(IntegrityError):
        store.get(K)
    assert store.get(k2) == b"something else entirely"


def test_unregistered_files_cannot_be_read(store, backend):
    backend.save(K, b"planted directly in storage")
    assert store.exists(K) is False
    with pytest.raises(ObjectNotFound):
        store.get(K)


def test_registered_but_missing_file(store, backend):
    store.put(K, b"x")
    backend.delete(K)
    assert store.exists(K) is False
    with pytest.raises(ObjectNotFound):
        store.get(K)


def test_failed_registration_rolls_back_the_file(store, backend, monkeypatch):
    def boom(obj):
        raise RuntimeError("db down")

    monkeypatch.setattr(store.registry, "record", boom)
    with pytest.raises(RuntimeError):
        store.put(K, b"x")
    assert not backend.exists(K)  # no unreadable orphan left behind


def test_put_refuses_to_overwrite_and_keeps_the_original_hash(store):
    first = store.put(K, b"first")
    with pytest.raises(Exception, match="already exists"):
        store.put(K, b"second")
    assert store.registry.get(K) == first
    assert store.get(K) == b"first"


def test_get_respects_max_bytes(store):
    store.put(K, b"x" * 100)
    with pytest.raises(Exception, match="larger"):
        store.get(K, max_bytes=10)


def test_delete_prefix_removes_files_and_records_segment_aligned(store):
    a1 = "tenants/acme/jobs/1/attempt-1/model.joblib"
    a10 = "tenants/acme/jobs/1/attempt-10/model.joblib"
    store.put(a1, b"1")
    store.put(a10, b"10")
    assert store.delete_prefix("tenants/acme/jobs/1/attempt-1") == 1
    assert store.registry.get(a1) is None and not store.backend.exists(a1)
    assert store.get(a10) == b"10"


def test_registry_prefix_delete_treats_underscore_literally(store):
    """'_' is a wildcard in SQL LIKE. 'a_b' must not delete 'aXb'."""
    store.put("tenants/acme/a_b/x", b"1")
    store.put("tenants/acme/aXb/x", b"2")
    store.registry.delete_prefix("tenants/acme/a_b")
    assert store.registry.get("tenants/acme/a_b/x") is None
    assert store.registry.get("tenants/acme/aXb/x") is not None


def test_presign_is_passed_through_and_unsupported_locally(store):
    with pytest.raises(PresignNotSupported):
        store.presign(K)


def test_registry_rejects_bad_keys(clean_db):
    reg = ObjectRegistry(clean_db)
    for op in (reg.get, reg.delete):
        with pytest.raises(InvalidKeyError):
            op("tenants/acme/../x")
    with pytest.raises(InvalidKeyError):
        reg.delete_prefix("tenants//x")


def test_database_rejects_malformed_hashes(clean_db):
    with psycopg.connect(clean_db, autocommit=True) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO objects (key, tenant_id, sha256, size_bytes) "
                "VALUES ('tenants/t/x', 't', 'not-a-hash', 1)"
            )
