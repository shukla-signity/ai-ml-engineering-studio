"""The storage contract every backend implements.

Backends move bytes. They know nothing about tenants beyond the key layout, and
nothing about the database. Integrity bookkeeping lives in `ObjectStore`.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import BinaryIO, Protocol, runtime_checkable

CHUNK = 1024 * 1024


class StorageError(Exception):
    pass


class ObjectNotFound(StorageError):
    pass


class ObjectExists(StorageError):
    pass


class ObjectTooLarge(StorageError):
    pass


class IntegrityError(StorageError):
    """Stored bytes do not match the recorded SHA-256 or size."""


class PresignNotSupported(StorageError):
    pass


@dataclass(frozen=True)
class StoredObject:
    key: str
    size: int
    sha256: str  # hex digest of the content (never an S3 ETag)


def iter_chunks(data: "bytes | bytearray | memoryview | BinaryIO") -> Iterator[bytes]:
    if isinstance(data, bytes | bytearray | memoryview):
        view = memoryview(data)
        for i in range(0, len(view), CHUNK):
            yield bytes(view[i : i + CHUNK])
        return
    while chunk := data.read(CHUNK):
        yield chunk


@runtime_checkable
class StorageBackend(Protocol):
    supports_presign: bool

    def save(
        self,
        key: str,
        data: "bytes | BinaryIO",
        *,
        max_bytes: int | None = None,
        overwrite: bool = False,
    ) -> StoredObject:
        """Store atomically (readers never see a partial object) and return the SHA-256
        of what was stored. Refuses to replace an existing key unless overwrite=True."""

    def load(self, key: str, *, max_bytes: int | None = None) -> bytes: ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> bool:
        """Delete one object. Returns whether it existed. Idempotent."""

    def delete_prefix(self, prefix: str) -> int:
        """Delete every object whose key equals ``prefix`` or starts with ``prefix + '/'``
        (segment-aligned: ``.../attempt-1`` never matches ``.../attempt-10``)."""

    def list_keys(self, prefix: str) -> list[str]: ...

    def presign(self, key: str, expires_seconds: int = 300) -> str:
        """A time-limited direct URL, for backends that support it (S3/Garage).
        Others raise PresignNotSupported."""
