"""In-memory backend. Used by tests and as proof that the `StorageBackend`
contract is not secretly tied to the filesystem. Not shared across processes."""

import hashlib
import threading
from typing import BinaryIO

from studio.storage.base import (
    ObjectExists,
    ObjectNotFound,
    ObjectTooLarge,
    PresignNotSupported,
    StorageError,
    StoredObject,
    iter_chunks,
)
from studio.storage.keys import validate_key, validate_prefix


def _under(key: str, prefix: str) -> bool:
    return key == prefix or key.startswith(prefix + "/")


class MemoryBackend:
    supports_presign = False

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def save(
        self,
        key: str,
        data: "bytes | BinaryIO",
        *,
        max_bytes: int | None = None,
        overwrite: bool = False,
    ) -> StoredObject:
        validate_key(key)
        digest, buf = hashlib.sha256(), bytearray()
        for chunk in iter_chunks(data):
            buf += chunk
            if max_bytes is not None and len(buf) > max_bytes:
                raise ObjectTooLarge(f"object larger than {max_bytes} bytes")
            digest.update(chunk)
        with self._lock:
            # Mirror a filesystem: a key cannot be both an object and a "directory".
            for other in self._objects:
                if other != key and (_under(other, key) or _under(key, other)):
                    raise StorageError("key conflicts with an existing object or prefix")
            if key in self._objects and not overwrite:
                raise ObjectExists("object already exists")
            self._objects[key] = bytes(buf)
        return StoredObject(key=key, size=len(buf), sha256=digest.hexdigest())

    def load(self, key: str, *, max_bytes: int | None = None) -> bytes:
        validate_key(key)
        with self._lock:
            data = self._objects.get(key)
        if data is None:
            raise ObjectNotFound(key)
        if max_bytes is not None and len(data) > max_bytes:
            raise ObjectTooLarge(f"object larger than {max_bytes} bytes")
        return data

    def exists(self, key: str) -> bool:
        validate_key(key)
        with self._lock:
            return key in self._objects

    def delete(self, key: str) -> bool:
        validate_key(key)
        with self._lock:
            return self._objects.pop(key, None) is not None

    def delete_prefix(self, prefix: str) -> int:
        validate_prefix(prefix)
        with self._lock:
            doomed = [k for k in self._objects if _under(k, prefix)]
            for k in doomed:
                del self._objects[k]
        return len(doomed)

    def list_keys(self, prefix: str) -> list[str]:
        validate_prefix(prefix)
        with self._lock:
            return sorted(k for k in self._objects if _under(k, prefix))

    def presign(self, key: str, expires_seconds: int = 300) -> str:
        validate_key(key)
        raise PresignNotSupported("the memory backend cannot create direct URLs")
