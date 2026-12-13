"""Local-filesystem backend.

Safety properties:
* Keys are validated (see keys.py) AND the resolved path must stay inside the
  storage root, so even a symlink planted inside the root cannot lead out of it.
* Writes go to a temp file in the destination directory, are hashed while
  written, fsynced, then published with an atomic link/rename. A crash or a
  failed upload never leaves a partial object visible under its real key.
* Temp files start with ".tmp-"; legal keys cannot, so they never collide.
"""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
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
from studio.storage.keys import InvalidKeyError, validate_key, validate_prefix

TMP_PREFIX = ".tmp-"


class LocalBackend:
    supports_presign = False

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str, *, prefix: bool = False) -> Path:
        (validate_prefix if prefix else validate_key)(key)
        path = (self.root / key).resolve()
        if path == self.root or not path.is_relative_to(self.root):
            raise InvalidKeyError("key resolves outside the storage root")
        return path

    def save(
        self,
        key: str,
        data: "bytes | BinaryIO",
        *,
        max_bytes: int | None = None,
        overwrite: bool = False,
    ) -> StoredObject:
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except (FileExistsError, NotADirectoryError) as exc:
            raise StorageError("key conflicts with an existing object") from exc

        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=TMP_PREFIX)
        tmp = Path(tmp_name)
        try:
            digest, size = hashlib.sha256(), 0
            with os.fdopen(fd, "wb") as out:
                for chunk in iter_chunks(data):
                    size += len(chunk)
                    if max_bytes is not None and size > max_bytes:
                        raise ObjectTooLarge(f"object larger than {max_bytes} bytes")
                    digest.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            self._publish(tmp, path, overwrite)
        finally:
            tmp.unlink(missing_ok=True)
        return StoredObject(key=key, size=size, sha256=digest.hexdigest())

    @staticmethod
    def _publish(tmp: Path, path: Path, overwrite: bool) -> None:
        try:
            if overwrite:
                os.replace(tmp, path)
            else:
                os.link(tmp, path)  # atomic and fails if the key already exists
        except FileExistsError as exc:
            raise ObjectExists("object already exists") from exc
        except IsADirectoryError as exc:
            raise StorageError("key conflicts with an existing prefix") from exc
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass  # durability of the directory entry is best-effort

    def load(self, key: str, *, max_bytes: int | None = None) -> bytes:
        path = self._path(key)
        if not path.is_file():
            raise ObjectNotFound(key)
        try:
            with open(path, "rb") as f:
                data = f.read() if max_bytes is None else f.read(max_bytes + 1)
        except FileNotFoundError as exc:
            raise ObjectNotFound(key) from exc
        if max_bytes is not None and len(data) > max_bytes:
            raise ObjectTooLarge(f"object larger than {max_bytes} bytes")
        return data

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def delete(self, key: str) -> bool:
        path = self._path(key)
        if not path.is_file():
            return False
        path.unlink(missing_ok=True)
        return True

    def delete_prefix(self, prefix: str) -> int:
        path = self._path(prefix, prefix=True)
        if path.is_file():
            path.unlink(missing_ok=True)
            return 1
        if not path.is_dir():
            return 0
        count = sum(1 for f in path.rglob("*") if f.is_file() and not f.name.startswith(TMP_PREFIX))
        shutil.rmtree(path, ignore_errors=True)
        return count

    def list_keys(self, prefix: str) -> list[str]:
        path = self._path(prefix, prefix=True)
        if path.is_file():
            return [prefix]
        if not path.is_dir():
            return []
        keys = []
        for f in sorted(path.rglob("*")):
            if f.is_symlink() or not f.is_file() or f.name.startswith(TMP_PREFIX):
                continue
            key = f.relative_to(self.root).as_posix()
            try:
                validate_key(key)
            except InvalidKeyError:
                continue  # something placed there from outside; not one of ours
            keys.append(key)
        return keys

    def presign(self, key: str, expires_seconds: int = 300) -> str:
        validate_key(key)
        raise PresignNotSupported("the local backend cannot create direct URLs")
