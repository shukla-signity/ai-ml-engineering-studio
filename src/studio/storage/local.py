"""Minimal local-disk store for Phase 1.

Phase 3 replaces this with a `StorageBackend` protocol that also enforces tenant
prefixes and records SHA-256 hashes. The id validation here already blocks path
traversal: ids are server-generated uuid4 hex strings and nothing else is accepted.
"""

import json
import re
import uuid
from pathlib import Path
from typing import Any

_ID = re.compile(r"^[0-9a-f]{32}$")


class InvalidIdError(ValueError):
    pass


def attempt_key(job_id: int, attempt: int) -> str:
    return f"jobs/{int(job_id)}/attempt-{int(attempt)}"


class LocalStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        for kind in ("datasets", "models", "jobs"):
            (self.root / kind).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def check_id(item_id: str) -> str:
        if not _ID.fullmatch(item_id):
            raise InvalidIdError("invalid id")
        return item_id

    def path(self, kind: str, item_id: str, name: str) -> Path:
        if kind not in ("datasets", "models"):
            raise InvalidIdError(f"unknown kind: {kind}")
        return self.root / kind / self.check_id(item_id) / name

    def attempt_dir(self, job_id: int, attempt: int) -> Path:
        """Attempt-scoped output location: a late or retried attempt can never
        overwrite the output of the attempt that won."""
        return self.root / attempt_key(job_id, attempt)

    def resolve_output(self, output_key: str) -> Path:
        """Turn a DB-recorded output key into a path, refusing anything outside the root."""
        p = (self.root / output_key).resolve()
        if not p.is_relative_to(self.root.resolve()):
            raise InvalidIdError("output key escapes storage root")
        return p

    def write_bytes(self, kind: str, item_id: str, name: str, data: bytes) -> Path:
        p = self.path(kind, item_id, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def write_json(self, kind: str, item_id: str, name: str, obj: Any) -> None:
        self.write_bytes(kind, item_id, name, json.dumps(obj).encode())

    def read_json(self, kind: str, item_id: str, name: str) -> Any:
        p = self.path(kind, item_id, name)
        if not p.exists():
            raise FileNotFoundError(f"{kind}/{item_id}")
        return json.loads(p.read_text())

    def exists(self, kind: str, item_id: str, name: str) -> bool:
        return self.path(kind, item_id, name).exists()
