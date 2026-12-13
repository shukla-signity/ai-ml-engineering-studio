"""ObjectStore: a backend plus the hash registry.

This is what application code uses. Writes record the SHA-256; reads verify it.
"""

import hashlib
import logging
from typing import BinaryIO

from studio.storage.base import IntegrityError, ObjectNotFound, StorageBackend, StoredObject
from studio.storage.registry import ObjectRegistry

log = logging.getLogger("studio.storage")


class ObjectStore:
    def __init__(self, backend: StorageBackend, registry: ObjectRegistry):
        self.backend = backend
        self.registry = registry

    def put(
        self,
        key: str,
        data: "bytes | BinaryIO",
        *,
        max_bytes: int | None = None,
        overwrite: bool = False,
    ) -> StoredObject:
        obj = self.backend.save(key, data, max_bytes=max_bytes, overwrite=overwrite)
        try:
            self.registry.record(obj)
        except Exception:
            if not overwrite:
                self.backend.delete(key)  # don't leave an unregistered (unreadable) object
            raise
        return obj

    def get(self, key: str, *, max_bytes: int | None = None) -> bytes:
        """Load and verify. Only registered objects can be read, and the bytes must
        match the recorded size and SHA-256 or IntegrityError is raised."""
        expected = self.registry.get(key)
        if expected is None:
            raise ObjectNotFound(f"{key} is not registered")
        data = self.backend.load(key, max_bytes=max_bytes)
        actual = hashlib.sha256(data).hexdigest()
        if len(data) != expected.size or actual != expected.sha256:
            log.error("integrity check failed for %s", key)
            raise IntegrityError(f"{key} does not match its recorded SHA-256")
        return data

    def exists(self, key: str) -> bool:
        return self.registry.get(key) is not None and self.backend.exists(key)

    def delete(self, key: str) -> None:
        self.registry.delete(key)
        self.backend.delete(key)

    def delete_prefix(self, prefix: str) -> int:
        # Registry first: a half-finished delete leaves unreachable files, never
        # records that point at missing files.
        self.registry.delete_prefix(prefix)
        return self.backend.delete_prefix(prefix)

    def presign(self, key: str, expires_seconds: int = 300) -> str:
        return self.backend.presign(key, expires_seconds)
