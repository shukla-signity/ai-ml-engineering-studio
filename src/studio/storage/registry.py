"""Database record of every stored object: key, size and SHA-256.

The database is the source of truth for what an object *should* contain. The
backend only holds bytes. Comparing the two on every read catches corruption,
tampering with files on disk, and replacement by another object.
"""

import psycopg
from psycopg.rows import dict_row

from studio.storage.base import StoredObject
from studio.storage.keys import tenant_of, validate_key, validate_prefix


class ObjectRegistry:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    def record(self, obj: StoredObject) -> None:
        validate_key(obj.key)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO objects (key, tenant_id, sha256, size_bytes)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (key) DO UPDATE
                    SET sha256 = EXCLUDED.sha256, size_bytes = EXCLUDED.size_bytes,
                        created_at = now()
                """,
                (obj.key, tenant_of(obj.key), obj.sha256, obj.size),
            )

    def get(self, key: str) -> StoredObject | None:
        validate_key(key)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT key, size_bytes, sha256 FROM objects WHERE key = %s", (key,)
            ).fetchone()
        return StoredObject(row["key"], row["size_bytes"], row["sha256"]) if row else None

    def delete(self, key: str) -> None:
        validate_key(key)
        with self._connect() as conn:
            conn.execute("DELETE FROM objects WHERE key = %s", (key,))

    def delete_prefix(self, prefix: str) -> int:
        validate_prefix(prefix)
        with self._connect() as conn:
            # starts_with() is a plain string test: no LIKE wildcards ('_' is one!) to escape.
            cur = conn.execute(
                "DELETE FROM objects WHERE key = %s OR starts_with(key, %s)",
                (prefix, prefix + "/"),
            )
            return cur.rowcount
