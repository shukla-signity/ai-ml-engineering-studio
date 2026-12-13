"""Storage keys and ids: the single place that decides what a legal key looks like.

Every object lives under ``tenants/<tenant_id>/<segment>/<segment>/...``. Keys are
built by the server from validated parts and are re-validated by every backend,
so a bad key is refused no matter which code path produced it.

A segment is 1-128 ASCII characters from ``A-Za-z0-9._-`` and cannot start with
a dot. That alone rules out ``.``, ``..``, hidden files, backslashes, spaces,
percent-encoding, NUL, newlines and non-ASCII look-alikes. Slashes only ever
separate segments, and empty segments (``a//b``, leading or trailing ``/``) are
refused.
"""

import re
import uuid

MAX_KEY_BYTES = 400  # Garage allows 479; leave headroom
MAX_SEGMENT_CHARS = 128

_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.ASCII)
_TENANT = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.ASCII)
_ID = re.compile(r"[0-9a-f]{32}", re.ASCII)

TENANTS_ROOT = "tenants"


class InvalidKeyError(ValueError):
    """A storage key or prefix is not legal. Raised for server-built keys, so it
    indicates a bug or an attack that got past input validation."""


class InvalidIdError(ValueError):
    """A client-supplied id is not a well-formed server-generated id."""


def new_id() -> str:
    return uuid.uuid4().hex


def check_id(item_id: str) -> str:
    if not isinstance(item_id, str) or not _ID.fullmatch(item_id):
        raise InvalidIdError("invalid id")
    return item_id


def validate_tenant_id(tenant_id: str) -> str:
    if not isinstance(tenant_id, str) or not _TENANT.fullmatch(tenant_id):
        raise InvalidKeyError("invalid tenant id")
    return tenant_id


def _segment(part: str) -> str:
    if not isinstance(part, str) or not _SEGMENT.fullmatch(part):
        raise InvalidKeyError(f"invalid key segment: {part!r}")
    return part


def tenant_key(tenant_id: str, *parts: str) -> str:
    """Build ``tenants/<tenant_id>/<part>/...``. Each part is one segment."""
    key = "/".join((TENANTS_ROOT, validate_tenant_id(tenant_id), *map(_segment, parts)))
    if len(key.encode()) > MAX_KEY_BYTES:
        raise InvalidKeyError("key too long")
    return key


def parse_key(key: str, *, min_parts: int = 3) -> tuple[str, tuple[str, ...]]:
    """Validate ``key`` and return (tenant_id, remaining segments).

    ``min_parts`` counts every segment including ``tenants`` and the tenant id:
    3 for an object key (needs at least one segment below the tenant), 2 for a
    prefix that may name a whole tenant.
    """
    if not isinstance(key, str) or len(key.encode(errors="replace")) > MAX_KEY_BYTES:
        raise InvalidKeyError("invalid key")
    parts = key.split("/")
    if len(parts) < min_parts or parts[0] != TENANTS_ROOT:
        raise InvalidKeyError(f"key must look like tenants/<tenant>/...: {key[:80]!r}")
    tenant_id = validate_tenant_id(parts[1])
    rest = tuple(_segment(p) for p in parts[2:])
    return tenant_id, rest


def validate_key(key: str) -> str:
    parse_key(key, min_parts=3)
    return key


def validate_prefix(prefix: str) -> str:
    parse_key(prefix, min_parts=2)
    return prefix


def tenant_of(key: str) -> str:
    return parse_key(key, min_parts=2)[0]


def attempt_prefix(tenant_id: str, job_id: int, attempt: int) -> str:
    """Where one attempt of one job writes. Attempt-scoped, so a retried or late
    attempt can never overwrite the output of the attempt that won."""
    return tenant_key(tenant_id, "jobs", str(int(job_id)), f"attempt-{int(attempt)}")
