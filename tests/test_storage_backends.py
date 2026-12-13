"""One contract, run against every backend. A new backend (Garage/S3) must pass this too."""

import hashlib
import io
import os

import pytest

from studio.storage.base import (
    ObjectExists,
    ObjectNotFound,
    ObjectTooLarge,
    PresignNotSupported,
    StorageBackend,
    StorageError,
)
from studio.storage.keys import InvalidKeyError
from studio.storage.local import TMP_PREFIX, LocalBackend
from studio.storage.memory import MemoryBackend
from tests.test_storage_keys import EVIL_KEYS, EVIL_PREFIXES

K = "tenants/acme/datasets/d1/data.parquet"


@pytest.fixture(params=["local", "memory"])
def any_backend(request, tmp_path) -> StorageBackend:
    return LocalBackend(tmp_path / "root") if request.param == "local" else MemoryBackend()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_both_backends_satisfy_the_protocol(any_backend):
    assert isinstance(any_backend, StorageBackend)


def test_save_load_roundtrip_reports_size_and_content_sha256(any_backend):
    obj = any_backend.save(K, b"hello")
    assert (obj.key, obj.size, obj.sha256) == (K, 5, sha(b"hello"))
    assert any_backend.load(K) == b"hello"
    assert any_backend.exists(K)


def test_streams_and_hashes_large_input_in_chunks(any_backend):
    data = os.urandom(3 * 1024 * 1024 + 123)
    obj = any_backend.save(K, io.BytesIO(data))
    assert obj.size == len(data) and obj.sha256 == sha(data)
    assert any_backend.load(K) == data


def test_empty_object_is_allowed(any_backend):
    assert any_backend.save(K, b"").sha256 == sha(b"")
    assert any_backend.load(K) == b""


def test_save_does_not_overwrite_by_default(any_backend):
    any_backend.save(K, b"original")
    with pytest.raises(ObjectExists):
        any_backend.save(K, b"replacement")
    assert any_backend.load(K) == b"original"


def test_overwrite_true_replaces(any_backend):
    any_backend.save(K, b"v1")
    obj = any_backend.save(K, b"v2", overwrite=True)
    assert any_backend.load(K) == b"v2" and obj.sha256 == sha(b"v2")


def test_max_bytes_is_enforced_and_leaves_nothing_behind(any_backend):
    assert any_backend.save(K, b"x" * 10, max_bytes=10).size == 10
    any_backend.delete(K)
    with pytest.raises(ObjectTooLarge):
        any_backend.save(K, b"x" * 11, max_bytes=10)
    assert not any_backend.exists(K)
    assert any_backend.list_keys("tenants/acme") == []
    any_backend.save(K, b"x" * 11)
    with pytest.raises(ObjectTooLarge):
        any_backend.load(K, max_bytes=10)


def test_missing_object(any_backend):
    with pytest.raises(ObjectNotFound):
        any_backend.load(K)
    assert any_backend.exists(K) is False
    assert any_backend.delete(K) is False  # idempotent


def test_delete(any_backend):
    any_backend.save(K, b"x")
    assert any_backend.delete(K) is True
    assert any_backend.delete(K) is False
    assert not any_backend.exists(K)


def test_a_key_cannot_be_both_an_object_and_a_prefix(any_backend):
    any_backend.save("tenants/acme/a/b", b"x")
    with pytest.raises(StorageError):
        any_backend.save("tenants/acme/a", b"y")  # 'a' is already a prefix
    any_backend.save("tenants/acme/c", b"x")
    with pytest.raises(StorageError):
        any_backend.save("tenants/acme/c/d", b"y")  # 'c' is already an object
    assert any_backend.load("tenants/acme/a/b") == b"x"


def test_loading_a_prefix_is_not_found(any_backend):
    any_backend.save("tenants/acme/a/b", b"x")
    with pytest.raises(ObjectNotFound):
        any_backend.load("tenants/acme/a")


def test_delete_prefix_is_segment_aligned(any_backend):
    keys = [
        "tenants/acme/jobs/1/attempt-1/model.joblib",
        "tenants/acme/jobs/1/attempt-1/meta.json",
        "tenants/acme/jobs/1/attempt-10/model.joblib",  # shares the string prefix, not the segment
        "tenants/acme/jobs/1/attempt-1.bak/x",
    ]
    for k in keys:
        any_backend.save(k, b"x")
    assert any_backend.delete_prefix("tenants/acme/jobs/1/attempt-1") == 2
    assert any_backend.list_keys("tenants/acme") == sorted(keys[2:])
    assert any_backend.delete_prefix("tenants/acme/jobs/1/attempt-1") == 0  # idempotent


def test_delete_prefix_cannot_cross_tenants(any_backend):
    for k in ("tenants/a/x", "tenants/a/y/z", "tenants/ab/x", "tenants/b/x"):
        any_backend.save(k, b"x")
    assert any_backend.delete_prefix("tenants/a") == 2
    assert any_backend.list_keys("tenants/ab") == ["tenants/ab/x"]  # 'a' is not a prefix of 'ab'
    assert any_backend.exists("tenants/b/x")


def test_list_keys(any_backend):
    assert any_backend.list_keys("tenants/acme") == []
    for k in ("tenants/acme/b", "tenants/acme/a/2", "tenants/acme/a/1", "tenants/zed/x"):
        any_backend.save(k, b"x")
    assert any_backend.list_keys("tenants/acme") == [
        "tenants/acme/a/1",
        "tenants/acme/a/2",
        "tenants/acme/b",
    ]
    assert any_backend.list_keys("tenants/acme/a") == ["tenants/acme/a/1", "tenants/acme/a/2"]
    assert any_backend.list_keys("tenants/acme/b") == ["tenants/acme/b"]


def test_presign_is_explicitly_unsupported(any_backend):
    assert any_backend.supports_presign is False
    with pytest.raises(PresignNotSupported):
        any_backend.presign(K)


@pytest.mark.parametrize("key", [k for k in EVIL_KEYS])
def test_every_operation_refuses_evil_keys(any_backend, key):
    with pytest.raises(InvalidKeyError):
        any_backend.save(key, b"x")
    for op in (any_backend.load, any_backend.exists, any_backend.delete, any_backend.presign):
        with pytest.raises(InvalidKeyError):
            op(key)


@pytest.mark.parametrize("prefix", EVIL_PREFIXES)
def test_prefix_operations_refuse_evil_prefixes(any_backend, prefix):
    with pytest.raises(InvalidKeyError):
        any_backend.delete_prefix(prefix)
    with pytest.raises(InvalidKeyError):
        any_backend.list_keys(prefix)


# ---- local-filesystem specifics ------------------------------------------------


class ExplodingStream:
    """Yields some bytes and then fails, like a dropped upload."""

    def __init__(self):
        self.calls = 0

    def read(self, n=-1):
        self.calls += 1
        if self.calls == 1:
            return b"partial data"
        raise ConnectionError("client went away")


def test_interrupted_write_leaves_no_object_and_no_temp_file(backend):
    with pytest.raises(ConnectionError):
        backend.save(K, ExplodingStream())
    assert not backend.exists(K)
    leftovers = [p.name for p in (backend.root / "tenants/acme/datasets/d1").iterdir()]
    assert leftovers == []  # not even a .tmp- file


def test_failed_overwrite_keeps_the_old_object(backend):
    backend.save(K, b"good")
    with pytest.raises(ConnectionError):
        backend.save(K, ExplodingStream(), overwrite=True)
    assert backend.load(K) == b"good"


def test_hostile_keys_never_touch_anything_outside_the_root(tmp_path):
    root = tmp_path / "root"
    backend = LocalBackend(root)
    (tmp_path / "victim.txt").write_text("precious")
    before = sorted(os.listdir(tmp_path))
    for key in EVIL_KEYS:
        for op in (lambda k: backend.save(k, b"pwn"), backend.load, backend.delete):
            with pytest.raises(InvalidKeyError):
                op(key)
    assert sorted(os.listdir(tmp_path)) == before
    assert (tmp_path / "victim.txt").read_text() == "precious"


def test_symlink_inside_root_cannot_lead_outside(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    backend = LocalBackend(root)
    (root / "tenants").mkdir()
    os.symlink(outside, root / "tenants" / "evil")  # a tenant directory that points out

    with pytest.raises(InvalidKeyError):
        backend.load("tenants/evil/secret.txt")
    with pytest.raises(InvalidKeyError):
        backend.save("tenants/evil/new.txt", b"x")
    with pytest.raises(InvalidKeyError):
        backend.delete("tenants/evil/secret.txt")
    with pytest.raises(InvalidKeyError):
        backend.delete_prefix("tenants/evil")
    assert (outside / "secret.txt").read_text() == "secret"
    assert [p.name for p in outside.iterdir()] == ["secret.txt"]


def test_symlinked_file_is_not_listed_and_not_readable(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    backend = LocalBackend(root)
    backend.save("tenants/acme/real", b"ok")
    os.symlink(outside / "secret.txt", root / "tenants/acme/link")
    assert backend.list_keys("tenants/acme") == ["tenants/acme/real"]
    with pytest.raises(InvalidKeyError):
        backend.load("tenants/acme/link")


def test_foreign_files_and_temp_files_are_not_listed(backend):
    backend.save("tenants/acme/ok", b"x")
    (backend.root / "tenants/acme/not a key.txt").write_text("x")
    (backend.root / f"tenants/acme/{TMP_PREFIX}abc").write_text("x")
    assert backend.list_keys("tenants/acme") == ["tenants/acme/ok"]
    assert (
        backend.delete_prefix("tenants/acme") == 1 + 1
    )  # 'ok' + the foreign file counts as a file


def test_root_itself_can_never_be_a_target(backend):
    with pytest.raises(InvalidKeyError):
        backend.delete_prefix("tenants")
    with pytest.raises(InvalidKeyError):
        backend.delete_prefix(".")
