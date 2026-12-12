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


class LocalStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        for kind in ("datasets", "models"):
            (self.root / kind).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def path(self, kind: str, item_id: str, name: str) -> Path:
        if kind not in ("datasets", "models"):
            raise InvalidIdError(f"unknown kind: {kind}")
        if not _ID.fullmatch(item_id):
            raise InvalidIdError("invalid id")
        return self.root / kind / item_id / name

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
