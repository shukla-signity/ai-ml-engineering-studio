# 0003: Storage layer, integrity hashes and datasets (Phase 3)

## Storage contract
`StorageBackend` (`src/studio/storage/base.py`) is a Protocol: `save`, `load`, `exists`,
`delete`, `delete_prefix`, `list_keys`, `presign`. Two implementations ship:
`LocalBackend` (real) and `MemoryBackend` (tests, and proof the interface is swappable).
`tests/test_storage_backends.py` is a single contract suite run against both; a future
Garage/S3 backend must pass the same suite.

## Keys are the security boundary
Every object key is `tenants/<tenant>/<segment>/...`. `keys.py` is the only place that
decides what is legal:
- a segment is 1-128 ASCII chars from `A-Za-z0-9._-`, **cannot start with a dot**;
- that rules out `.`/`..`, hidden files, backslashes, spaces, `%2e`, NUL, newlines,
  full-width/unicode look-alikes; empty segments (`a//b`, leading/trailing `/`) are refused;
- tenant ids are lower-case slugs; keys are limited to 400 bytes (Garage allows 479);
- `fullmatch`, never `match`/`$` (a trailing `\n` slips past `$`; there is a test).

Defence in depth in `LocalBackend`: after validation the path is **resolved** and must stay
inside the storage root, so a symlink planted inside the root cannot lead out of it
(tests create such a symlink and try load/save/delete/delete_prefix through it).
Client-supplied ids are a separate, stricter type (32 hex chars); a bad one is a 404.

## Atomic, hash-while-writing saves
Write to `.tmp-*` in the destination directory (legal keys cannot start with a dot, so no
collision), hashing and counting while streaming, `fsync`, then publish with `os.link`
(fails if the key exists) or `os.replace` (when `overwrite=True`). A failed or interrupted
upload leaves no partial object (tested with a stream that dies mid-read). Objects are
not overwritten by default.
Requires a filesystem with hard links. The directory fsync after publishing is best effort.

## Integrity: the database says what an object should be
`objects(key, tenant_id, sha256, size_bytes)` is written by `ObjectStore.put` and checked
by `ObjectStore.get` on **every read**: unregistered files cannot be read at all, and any
size or SHA-256 mismatch raises `IntegrityError` before the bytes are used. Tests cover
same-size tampering, truncation, appending, swapping in another valid object, and a
planted unregistered file. The API refuses to call `joblib.load` on a model that fails
the check (a test makes `joblib.load` explode to prove it is never reached).
We hash the content ourselves; an S3/Garage ETag on multipart uploads is not a SHA-256
(report section 2.1).

Ordering rules: file first, then record (a crash leaves an unreachable file, never a record
pointing at nothing); when deleting, record first. `delete_prefix` is segment-aligned
(`attempt-1` never matches `attempt-10`) in the backends and in SQL (`starts_with`, not
`LIKE`, because `_` is a LIKE wildcard).

## Tenants
Everything is already tenant-scoped (`tenants/<id>/...`, `datasets.tenant_id`, job
payload `tenant_id`, `DatasetRepo.get(tenant, id)`), but until Phase 4 there is no login:
`get_tenant()` returns `default_tenant`. Tests override that dependency to prove another
tenant cannot see, train on, cancel, or predict with someone else's data. Phase 4 only
replaces that one function.

## Datasets
CSV -> strict validation -> Polars -> Parquet (zstd) -> stored and registered. The raw CSV
is not kept. Rejected with a readable message: empty file, header only, duplicate or
empty column names (Polars silently renames duplicates, so the header is read separately),
non-UTF-8 bytes, ragged rows, > 500 columns, unprintable names. Repaired and reported:
`NaN`/`inf` become missing. Type inference scans every row (a stray string at row 50,000
makes the column text instead of crashing later). Dates stay text until Phase 5.

The profile (row count, per-column type, nulls, unique count, numeric min/max/mean) and
warnings (`constant`, `all_null`, `mostly_missing`, `looks_like_id`, `non_finite_replaced`)
are stored as JSONB with `allow_nan=False`-safe values.

## Known limits / next
- `looks_like_id` is only a warning; training still uses such a column (Phase 5 should
  exclude it and detect leakage).
- Whole objects are loaded into memory (fine at the 50 MB upload cap; streaming reads
  would be needed for large data).
- `presign` is part of the contract but only a Garage/S3 backend can implement it; it is
  unexercised against a real S3 server.
- Orphaned `.tmp-*` files from a hard-killed API process are harmless but not swept.
- The orphan-child race after a worker `kill -9` is bounded by the child's watchdog
  (about 0.5 s) and the sweeper's stale timeout; worst case is unreachable garbage.
