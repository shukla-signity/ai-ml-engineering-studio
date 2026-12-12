# 0001: Phase 1 is a deliberately thin slice

Phase 1 proves the whole loop (upload CSV -> train -> predict) before the real
machinery exists. Each shortcut below is intentional and has a phase that replaces it.

| Shortcut | Why acceptable now | Replaced in |
|---|---|---|
| Training runs inside the HTTP request | Fast on small data; keeps the slice simple | Phase 2 (job queue, child process) |
| Files and metadata as plain files under `storage_data/` | No DB needed yet | Phase 3 (StorageBackend), Phase 2/6 (DB tables) |
| User picks target column and classification vs regression | Keeps ML scope small | Phase 5 (task framing, readiness checks, model selection) |
| No auth or tenants | Single-user demo | Phase 4 |
| Unsigned joblib artifacts, loaded with `joblib.load` | We only load files this server wrote | Phase 6 (Ed25519 signed manifests) |
| pandas for CSV and features | Fine for sklearn at this size | Phase 3 (Polars + Parquet) |

Kept from the start: ids are server-generated uuid4 hex and validated by regex, so a
request cannot read or write outside the storage folder (tests cover traversal cases).
Uploads are capped at 50 MB and predictions at 1000 rows per request.
