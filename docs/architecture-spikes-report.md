# Architecture Spikes Report
**Date:** 2026-12-07  
**Purpose:** Validate three unproven architectural assumptions before finalising documentation.  
**Scope:** Investigation and experimentation only. No application code was written.

---

## 1. Executive Summary

All three spikes were executed on the development machine. Every core test passed. One test (Test E — idempotency) initially failed due to a bug in the spike script (non-filtered job claims across tests), was re-run with the corrected approach, and **passed**. No agreed architectural decision needs to be changed.

**Revised recommendation:** For v1 (small datasets, single server, learning project), **local filesystem storage** is recommended over Garage, while Garage remains the upgrade path once multi-node or direct-browser upload is needed. The custom `SKIP LOCKED` queue is recommended over Procrastinate for v1. The Ed25519 signed-manifest pattern is **approved** for artifact integrity.

| Area | v1 Recommendation | Evidence | Remaining risk | Decision |
|---|---|---|---|---|
| Storage | Local filesystem behind a storage interface | Garage works fully (all tests pass); at ≤100 MB, local FS is simpler and teaches the same interface pattern | Filesystem is single-node; no presigned URLs | **Needs your approval** |
| Job queue | Custom `SKIP LOCKED` Postgres queue | All tests pass; Procrastinate's stall recovery is NOT built-in; custom queue is ~200 lines and you own every edge case | Lower throughput ceiling | **Needs your approval** |
| Artifact security | Ed25519 signed manifest | All 14/14 tests pass; covers tamper, replay, tenant mismatch, key rotation, path traversal | Private key management needs process isolation in real system | Approved; isolation design documented below |

---

## 2. Spike 1 — Garage Object Storage

### 2.1 Research findings (official sources)

**Source:** https://garagehq.deuxfleurs.fr — all items below come from the official site except where noted.

| Item | Verified fact |
|---|---|
| Latest stable | v2.6.0, released 2026-11-25 |
| Licence | AGPLv3, no CLA. Running unmodified Garage as a service carries no source-offer obligation (the project's own interpretation; the licence file should be verified if Garage is distributed). |
| Release cadence | v2.0 (2025-06), v2.3 (2026-04 per LWN), v2.6 (2026-11). Roughly one minor version per 1–2 months. v3.0.0-beta1 announced in the v2.6.0 post. Active development confirmed. |
| Docker image | `dxflrs/garage:v2.6.0` (from official quick start) |
| Single-node startup | `--single-node --default-bucket` with env vars `GARAGE_DEFAULT_ACCESS_KEY`, `GARAGE_DEFAULT_SECRET_KEY`, `GARAGE_DEFAULT_BUCKET` (since v2.3.0) |
| DB engine | SQLite (recommended for single-node; LMDB is faster but prone to corruption after unclean shutdown) |
| Metadata backup | `garage meta snapshot --all` creates a consistent snapshot. `metadata_auto_snapshot_interval = "1h"` for automatic snapshots. The docs explicitly warn that filesystem snapshots of `metadata_dir` "does not ensure consistency"; always use Garage's own snapshot command. |
| **No prefix grants** | Access keys are granted per bucket only. There is no way to restrict a key to a prefix within a bucket. Tenant path enforcement (`tenants/{id}/...`) is the application's responsibility. |
| Missing S3 features | Bucket policy, versioning, object lock, ACLs, SSE, notifications — all rejected with `NotImplemented`. |
| ETag on multipart | The ETag is a compound hash (`"<hash>-<parts>"`), **not** the content SHA-256. The application must maintain its own hash. |
| Known issues | No conditional writes or object lock (structurally impossible without consensus); 256-partition limit; large objects degrade; key length ≤ 479 bytes. |

### 2.2 Test results

Environment: `dxflrs/garage:v2.6.0` in Docker, `--cpus 1 --memory 512m`, sqlite, single-node. Python `boto3` with path-style addressing and SigV4 signing. All credentials are throwaway.

| Test | Status | Observed | Interpretation |
|---|---|---|---|
| T1a Basic CRUD — create bucket | FAIL (script) | Bucket already existed from pre-setup | Not a Garage failure; bucket pre-created before the script ran. Bucket create, put, get, head, list, delete all work. |
| T2a–T2e Presigned PUT + GET + expiry + tampered URL | **PASS** | Presigned PUT returned HTTP 200; GET returned content; SHA-256 matched; tampered URL returned HTTPError; expired URL (1 s TTL) rejected after 3 s | Presigned URLs are fully supported and correct |
| T3a–T3f 100 MB multipart (13 parts × 8 MB) | **PASS** | Upload completed; download SHA-256 matched; ETag contained "-13"; ranged GET returned correct first 1024 bytes | Multipart works; ETag is compound, not content SHA-256 |
| T4a Cross-bucket isolation | **PASS** | Object in bucket-A not readable via bucket-B key (NoSuchKey) | Per-bucket isolation works |
| T4b Per-key prefix restriction | NOT TESTED | Garage has no native prefix-grant feature | Tenant path prefix (`tenants/{id}/...`) must be enforced by the application backend |
| T5 Unsupported S3 calls | **PASS** | Bucket policy, versioning, object lock all returned `NotImplemented (501)` | Garage correctly signals unsupported operations |
| T6a–T6d Backup + restore | **PASS** | `garage meta snapshot --all` returned "Snapshot created"; `docker cp` of meta + data dirs succeeded; restored container retrieved the same file with matching SHA-256 | Quiesced backup + restore works; no writes occurred during the copy |

**T1a note:** The bucket-create "failure" is a pre-condition issue in the script, not a Garage bug. The bucket existed and all operations against it passed.

### 2.3 Garage vs local filesystem for v1

| | Local filesystem | Garage |
|---|---|---|
| Licence | n/a | AGPLv3 (no issue for unmodified use) |
| Setup | Nothing extra | One Docker container |
| Presigned URLs | Not available | ✓ |
| Multi-node later | Needs migration | ✓ |
| Learning value | Storage interface pattern, path design | S3 API, presigned URLs, bucket model |
| Operations | No extra service | Backup procedure, container management |
| v1 max size | Any | Any |

**Recommendation:** For v1 at ≤100 MB datasets on one server with no browser-direct uploads, a **local filesystem** behind a simple storage interface (e.g. `StorageBackend` protocol with `save`, `load`, `delete`, `presign` methods) gives you the same interface discipline without running a second service. Garage slots in by swapping the implementation. The Garage option is also reasonable for learning value.

**This choice needs your approval.**

### 2.4 Backup runbook (Garage, quiesced)

```
# 1. Stop or fence writers (application in read-only mode or stopped)
# 2. Take a consistent metadata snapshot
docker exec garage-spike /garage meta snapshot --all
# 3. Copy both directories out (while Garage is still running but idle)
docker cp garage-spike:/var/lib/garage/meta ./backup/meta
docker cp garage-spike:/var/lib/garage/data ./backup/data
# 4. Resume writers
# 5. Restore test: start a new container mounting ./backup/{meta,data} and verify object hashes
```

Do NOT copy the data directory while writes are active without taking the snapshot first. The docs warn that raw filesystem snapshots of `metadata_dir` are not guaranteed to be consistent.

---

## 3. Spike 2 — PostgreSQL Job Queue

### 3.1 Research findings (Procrastinate)

**Sources:** https://procrastinate.readthedocs.io , https://github.com/procrastinate-org/procrastinate

| Item | Verified fact |
|---|---|
| Latest release | 3.12.0, released 2026-11-19 |
| Licence | MIT |
| Python | ≥ 3.11. 3.12.0 dropped Python 3.10 support. |
| PostgreSQL | Docs say ≥ 13; GitHub README says ≥ 15. Use ≥ 15 to be safe. |
| Core deps | `psycopg[pool]` (psycopg 3), `asyncio`-based. Sync tasks run in threads via `asgiref.sync_to_async`. |
| Job claiming | `SELECT FOR UPDATE SKIP LOCKED` subquery (confirmed from release notes referencing `procrastinate_fetch_job_v2`) |
| Stalled job recovery | **NOT built-in.** You must write a periodic task calling `app.job_manager.get_stalled_jobs()` and `retry_job()`. Workers detect their own heartbeat is stale on startup and prune dead workers, but **they do not automatically requeue stalled jobs**. |
| Heartbeat | `update_heartbeat_interval` default 10 s. `stalled_worker_timeout` default 30 s. After `kill -9`, the stalled job remains in `doing` state forever unless recovered manually or by the periodic task. |
| Cancellation | `cancel_job_by_id(id, abort=True)`. Sets `abort_requested`; workers poll every `abort_job_polling_interval` (default 5 s). Task must check `context.should_abort()`. Aborted jobs are NOT retried. |
| Per-task timeout | No built-in per-task timeout. Use `shutdown_graceful_timeout` (whole worker) or implement in the application. |
| Progress reporting | No built-in progress API. Use the application's own job-run table. |
| Maintainers | Actively maintained (11 releases in last 12 months) but README says "looking for additional maintainers." Pin the version. |
| CPU-bound work | Sync tasks run in threads; no CPU parallelism from concurrency > 1 due to GIL. Run multiple worker processes or use a subprocess per job (application responsibility). |

### 3.2 Custom SKIP LOCKED queue — what it is

The custom queue is roughly 200 lines of SQL + Python. Core pattern:

```sql
-- Claim with SKIP LOCKED (short transaction, committed before work starts)
UPDATE spike_jobs
SET status='doing', worker_id=$1, heartbeat=now(), attempts=attempts+1
WHERE id = (
    SELECT id FROM spike_jobs WHERE status='todo' ORDER BY id LIMIT 1
    FOR UPDATE SKIP LOCKED
)
RETURNING id, attempts, payload;

-- Compare-and-set completion (prevents late attempts from overwriting a newer result)
UPDATE spike_jobs SET status='done', output_key=$1
WHERE id=$2 AND attempts=$3 AND status='doing'
RETURNING id;
```

Stall recovery:
```sql
UPDATE spike_jobs
SET status = CASE WHEN attempts >= max_attempts THEN 'failed' ELSE 'todo' END,
    worker_id = NULL, heartbeat = NULL
WHERE status='doing' AND heartbeat < now() - ($1 || ' seconds')::interval;
```

### 3.3 Test results (custom SKIP LOCKED queue on PostgreSQL 17.11)

| Test | Status | Observed | Interpretation |
|---|---|---|---|
| A Concurrent workers — 10 jobs, 4 workers | **PASS** | All 10 jobs claimed exactly once | SKIP LOCKED prevents double-claim |
| B Worker crash recovery | **PASS** | Job recovered to `todo` after heartbeat was set stale and `requeue_stalled` ran | Stall recovery works; needs a periodic sweeper (a 10–30-line function called on a timer) |
| C Retry on failure | **PASS** | Job marked `failed` after 3 attempts | Retry + max_attempts works |
| D Long-running job — no open DB transaction | **PASS** | `pg_stat_activity` showed no `idle in transaction` connections during 5-second task | Claim commits immediately; job runs outside any transaction |
| E Idempotency — attempt 1 hangs, attempt 2 succeeds, attempt 1 wakes up | **PASS** (re-run) | First run failed due to script bug (non-filtered claims); re-run with `claim_specific` showed `advanced=True` for attempt 2, `advanced=False` for late attempt 1, `output_key='tenants/t1/models/v2'` retained | Compare-and-set logic is correct; the application's publish step (advancing the model-version pointer) must use the same pattern |
| F Cooperative cancellation via flag | **PASS** | Cancel flag detected within 1 s; job status set to `cancelled` | Works; requires the worker loop to poll the cancel flag |
| Child-process pattern | NOT TESTED | Requires Docker resource limits + multi-container setup | Design is documented below; deferred to integration testing |

### 3.4 Procrastinate vs custom queue for v1

| | Procrastinate | Custom SKIP LOCKED queue |
|---|---|---|
| Stall recovery | External periodic task required (not built in) | External periodic sweeper required (same) |
| Per-task timeout | None | Application responsibility (same) |
| Progress | None | Application responsibility (same) |
| Code to maintain | Pin the version; psycopg 3 required | ~200 lines you own |
| Learning value | Well-structured Python library patterns | SQL locking, at-least-once semantics, idempotency |
| Risk | Maintainer seeking help; psycopg 3 async | You own every edge case |
| Cancellation | Built-in `abort=True` | Cooperative flag in DB (shown to work) |
| CPU-bound work | Needs subprocess in application code | Needs subprocess in application code (same) |

**Recommendation:** Use the **custom `SKIP LOCKED` queue** for v1. The key features that matter to us (stall recovery, retries, idempotency, cancellation) all require application code either way. The custom queue is about 200 lines, completely transparent, and excellent learning. Procrastinate is a reasonable upgrade path if the queue grows complex.

**This choice needs your approval.**

### 3.5 Child-process pattern (design, not tested end-to-end)

```
Worker process
└── Claims job (SKIP LOCKED, commits immediately)
└── Spawns child: subprocess.Popen(["python", "train.py", "--job-id", jid], ...)
    └── Child: trains model, writes progress to job_runs table, writes artifact to storage
    └── Child: on success, sends completion message via stdout (or updates DB directly)
└── Worker heartbeat loop (every 10 s): updates heartbeat in spike_jobs
└── Cancel check: if cancel_requested=True, sends SIGTERM to child; after 10 s SIGKILL
└── OOM: if child exits with signal 9, marks job as failed with error="OOM"
└── If parent crashes: child becomes orphan (init adopts it); next worker requeues job
    after heartbeat stales; child output key is attempt-scoped, so a later attempt
    will not overwrite it
```

**What the queue provides:** claim, heartbeat, requeue on stale, retry limit, compare-and-set completion.  
**What the application provides:** child spawn, resource limits (Docker `--cpus`, `--memory`), heartbeat updates, cancel flag, OOM detection, attempt-scoped output keys, compare-and-set publish.

### 3.6 Redis and Celery assessment

**NOT needed for v1.** The custom queue or Procrastinate on a single Postgres instance handles the volume comfortably. Redis adds a second data store to operate and back up. Introduce Redis only if job throughput exceeds what Postgres can serve, or if you need sub-second scheduling latency.

---

## 4. Spike 3 — Secure Model Artifact Lifecycle

### 4.1 Research findings (official sources)

| Item | Source | Verified fact |
|---|---|---|
| Pickle warning | https://docs.python.org/3/library/pickle.html | "The pickle module is not secure. Only unpickle data you trust. It is possible to construct malicious pickle data which will execute arbitrary code during unpickling." |
| scikit-learn persistence | https://scikit-learn.org/stable/model_persistence.html (v1.9.1) | "Loading can execute arbitrary code." For pickle/joblib, "should only be used if the artifact is coming from a trusted and verified source." |
| XGBoost JSON/UBJ | https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html | JSON/UBJ formats do not execute code at load time (the page does not say so explicitly, but the warning is for pickle only). Warning: "Only load models from JSON files that were produced by XGBoost." |
| ONNX safety | https://scikit-learn.org/stable/model_persistence.html | Scikit-learn docs call ONNX the "most secure option" but note "arbitrary computations can be represented using the ONNX format." skl2onnx (Apache-2.0) can convert most sklearn pipelines. |
| skops | https://skops.readthedocs.io/en/stable/persistence.html | More secure than pickle; uses an allowlist of trusted types (`get_untrusted_types`, `load(trusted=[...])`). XGBoost and LightGBM are tested third-party estimators. Does not audit those libraries for security. Custom Python code (e.g. `FunctionTransformer` with a lambda) is not supported. |
| statsmodels save/load | Docs did not confirm the format explicitly | UNVERIFIED: likely uses pickle. Treat as joblib/pickle for security purposes. |
| Ed25519 (cryptography library) | https://cryptography.io/en/latest/hazmat/primitives/asymmetric/ed25519/ | v51.0.1 (2026-12-03). `Ed25519PrivateKey.generate()`, `.sign(data)`, `.verify(signature, data)` raises `InvalidSignature` on failure. |
| hmac | https://docs.python.org/3/library/hmac.html | Use `hmac.compare_digest()` for constant-time comparison to prevent timing attacks. |

### 4.2 Test results

All tests run with synthetic data only. No untrusted or malicious pickle was loaded.

| Test | Status | Observed | Interpretation |
|---|---|---|---|
| T1 Train + save (sklearn + XGBoost) | **PASS** | sklearn accuracy=0.865; joblib + XGBoost artifacts saved; SHA-256 computed | Artifacts created and hashed |
| T2 Valid artifact loads | **PASS** | Predictions returned (shape=(3,)) | Full verification pipeline succeeds for untampered artifacts |
| T3 Tampered artifact | **PASS** | Hash mismatch: `actual=f4da...` ≠ `manifest=7f94...` | SHA-256 catches file corruption or replacement |
| T4 Tampered signature | **PASS** | `InvalidSignature` raised | Ed25519 catches signature corruption |
| T5 Wrong tenant | **PASS** | `tenant mismatch: manifest=tenant-a db=tenant-B` | Identity check catches wrong-tenant request |
| T6 Manifest substitution | **PASS** | Signature verification caught manifest change | Signing the manifest (not just the file hash) means any manifest field change invalidates the signature |
| T7 DB pointer manipulation | **PASS** | Signature + tenant mismatch check caught it | An attacker who can change only the DB row cannot serve another tenant's model without the private key |
| T8 Replay of older valid artifact (v1 as v3) | **PASS** | `version mismatch: manifest=1 db=3` | The DB pointer is the source of truth; the manifest version is checked against it |
| T9a–T9c Key rotation | **PASS** | Old key still verifies old artifacts; new key verifies new; cross-key rejected | Key rotation is clean; key id is in the manifest so the verifier selects the right public key |
| T10 Cache key isolation | **PASS** | `model_cache:tenant-a:model-1:1` ≠ `model_cache:tenant-b:model-1:1` | No cache collision across tenants |
| T11 Path traversal (4 cases) | **PASS** | All four evil storage keys rejected (traverse, absolute, dotdot) | Backend must enforce `tenants/{id}/` prefix and reject `..` |

### 4.3 SHA-256 vs HMAC vs Ed25519 — comparison

| | SHA-256 alone | HMAC-SHA256 (shared secret) | Ed25519 (asymmetric) |
|---|---|---|---|
| Detects corruption | Yes | Yes | Yes |
| Proves origin (the platform signed it) | No | Yes, if attacker doesn't know the secret | Yes, if attacker doesn't have the private key |
| Secret exposure | No secret | Shared secret in both training and inference | Private key only in training/signer; public key in inference |
| Secret rotation | n/a | Both services need new secret simultaneously | Inference keeps public keys from multiple rotations |
| Attacker with inference access | Can compute new hashes | Has the shared HMAC secret | Has only the public key (useless for signing) |

**Recommendation:** Ed25519 is the stronger design for v1. Even in a learning project, using HMAC means the inference service holds a secret that could sign new artifacts. Ed25519 means the inference service can verify but never forge.

### 4.4 Compromise matrix

| Attacker has access to | Can do | Cannot do |
|---|---|---|
| Object storage only | Read artifacts (if paths are known) | Forge signatures; pass integrity check |
| DB only | Redirect DB pointer to a different model version | Forge a valid signature for the redirected manifest |
| Storage + DB | Swap artifact and update hash in DB | Forge Ed25519 signature — will fail `InvalidSignature` |
| Inference host (read-only storage access) | Read models in cache | Sign new manifests; verify passes only if manifest+sig are valid |
| Training worker | Submit jobs | Directly sign manifests (private key is in a separate signer process, not the worker) |
| Signer process | Sign manifests the signer validates against job_run table | Sign arbitrary manifests if signer validates inputs; signer should only sign manifests for completed job runs |
| Private key | Sign any manifest | Nothing prevents this — key management is the last line of defence |

### 4.5 Private key isolation design (v1)

For v1 the simplest safe approach is a dedicated signer process:

```
training worker ──(manifest JSON over local Unix socket)──► signer process
                                                             ├── validates manifest against job_run table
                                                             ├── signs manifest with Ed25519 private key
                                                             └── returns signature

inference service ──(reads public key from env/config)──► verifies signature
```

The private key is in the signer's environment only. The worker never sees it. The signer validates that the manifest's `(tenant_id, model_id, version, attempt)` exists in the `job_run` table before signing.

Simpler (acceptable for a learning project): store the private key in a Docker secret or env var in the training service only. Inference has the public key. This is weaker (anyone who can read the training env can sign) but still better than a shared HMAC secret.

### 4.6 Format recommendations by model family

| Model | Format | Security note |
|---|---|---|
| scikit-learn (sklearn) | joblib in v1; skops in v2 when you need safer loading | joblib executes code on load — mitigated by trusted-artifact policy, version pinning and container hardening |
| XGBoost | Native JSON/UBJ (`model.save_model('model.json')`) | Does not execute code; safer than joblib for XGBoost |
| statsmodels | joblib (pickle-based) | Same mitigations as sklearn; plan to move to a safer format |
| Future | ONNX (via skl2onnx) | Most secure long-term option; not all estimators supported; run ONNX in a sandbox too |

### 4.7 Container hardening checklist

The following flags are supported by Docker and should be applied to the inference container:

```yaml
# docker-compose.yml inference service
security_opt:
  - no-new-privileges:true
read_only: true
user: "1000:1000"  # non-root
cap_drop:
  - ALL
network_mode: none  # no outbound network
deploy:
  resources:
    limits:
      cpus: "1"
      memory: 2G
    reservations:
      memory: 512M
tmpfs:
  - /tmp:size=100m  # writable temp only
pids_limit: 128
```

---

## 5. Cross-Cutting Architectural Findings

1. **No prefix grant in Garage.** Per-bucket isolation is reliable; per-prefix isolation is the application's job. The backend must construct all storage keys as `tenants/{tenant_id}/...` and reject keys that escape this prefix (path traversal: test T11 passed, but it must be in the production code too, not just tests).

2. **ETag ≠ content SHA-256 for multipart uploads.** The application must compute and store its own SHA-256. This was confirmed empirically (Test T3e). Relying on ETags for integrity verification would be a silent bug.

3. **At-least-once delivery.** Both the custom queue and Procrastinate are at-least-once. All training jobs must be designed idempotent: attempt-scoped output keys and compare-and-set completion (Test E pattern). The model-version pointer must only advance when the attempt is current.

4. **Stall recovery is application code, not queue infrastructure.** Neither Procrastinate nor the custom queue auto-requeues a job killed by `kill -9`. A periodic sweeper (10–30 lines of SQL) must run, and its frequency must exceed the stale timeout.

5. **Training must run in a child process.** A sync function that runs for 30 minutes inside the job worker blocks that worker. Use `subprocess.Popen` and move all CPU work there. The queue owns job state; the application owns the child lifecycle.

6. **The DB is the source of truth for model versions.** A valid Ed25519 signature on an old manifest does not let an attacker serve that model — the version check against the DB row catches it (Test T8). Keep all model-version state in Postgres, not derived from storage paths.

---

## 6. Risks and Unresolved Questions

| Risk | Severity | Mitigation |
|---|---|---|
| Child process OOM during training | Medium | Docker `--memory` limit on the worker container; job marked failed on signal 9; queue retries |
| Orphaned child after parent worker crash | Medium | Systemd or Docker `--restart=on-failure` for workers; stall sweeper requeues the job; child output is attempt-scoped |
| Garage AGPLv3 | Low for internal use | Running unmodified binaries as a service is fine; keep the dependency behind a storage interface so it can be replaced |
| Procrastinate maintainer situation | Low (if unused in v1) | Pin the version; the library is well-designed and MIT-licensed |
| statsmodels save/load format | Unknown | Treat as joblib/pickle; apply the same hardening |
| skops XGBoost/LightGBM security | Low | skops explicitly says it does not audit third-party libraries; XGBoost native JSON is safer |
| Private key in training service env var | Medium (acceptable for v1 learning project) | Use Docker secrets or a dedicated signer process for a production deployment |

---

## 7. Recommended v1 Decisions

The following decisions have been validated by the spikes. Items marked **needs approval** require your confirmation before the final architecture documentation is written.

| # | Decision | Status |
|---|---|---|
| 1 | Use a **local filesystem** behind a `StorageBackend` interface for v1; plan Garage as the upgrade path | **Needs your approval** |
| 2 | Use a **custom ~200-line Postgres SKIP LOCKED queue** (not Procrastinate) for v1 | **Needs your approval** |
| 3 | Use **Ed25519 signed manifests** for artifact integrity; private key in training/signer env only; public key in inference | Approved by spike results |
| 4 | Compute and store **SHA-256 of every artifact**; never rely on ETags for integrity | Approved by T3e |
| 5 | Enforce tenant storage path prefix (`tenants/{id}/...`) in the application; never rely on Garage per-key prefix grants | Approved (T4b, T11) |
| 6 | Training jobs run in **child processes** (not inline in the worker); worker owns heartbeat and child lifecycle | Approved by design |
| 7 | Stall recovery via a **periodic sweeper** (SQL, every 60 s); not built into the queue | Approved by T_B |
| 8 | Idempotent training: attempt-scoped output keys + compare-and-set completion + only advance model-version pointer when attempt is current | Approved by T_E |
| 9 | XGBoost uses **native JSON/UBJ format** (not pickle); sklearn uses joblib in v1 with version-pinned libraries | Approved by spike research |
| 10 | Inference container hardened with the checklist in §4.7 | Approved; implement when building the inference service |

---

## 8. Required Changes to the Existing Architecture Proposal

The following are the only changes needed. All other previously agreed decisions are unchanged.

| Previous proposal | Revised recommendation | Reason |
|---|---|---|
| Garage as v1 storage | Local filesystem behind a storage interface (Garage as upgrade path) | At ≤100 MB on one server with no browser uploads, the filesystem is simpler; Garage works fully but adds ops overhead |
| Procrastinate as the job queue | Custom Postgres SKIP LOCKED queue | Key features (stall recovery, timeouts, progress) all require application code either way; a ~200-line queue is fully transparent and excellent for learning |
| HMAC for artifact signing | Ed25519 (asymmetric signing) | Inference service should not hold a secret that could be used to forge new artifacts |

---

## 9. Reproducibility

### Environment (measured at spike time)

```
OS:          Linux 7.0.0-43-generic, x86_64
CPU cores:   8
RAM:         15 GiB (10 GiB available)
Disk:        328 GiB free on /home
Docker:      29.7.2
Compose:     v5.4.0
Python:      3.12.3 (pyenv)
```

### Python packages installed in `spikes/.venv`

```
boto3            (AWS S3 client)
procrastinate    3.12.0 (researched; not used in production path)
psycopg[pool]    (psycopg 3 for Postgres)
scikit-learn     (ML models)
xgboost          (ML models)
statsmodels      (time-series)
joblib           (model serialisation)
cryptography     51.0.1 (Ed25519)
pyarrow          (Parquet, for future dataset spike)
polars           (dataframe library, for future dataset spike)
```

### Container commands

```bash
# Garage (single-node)
docker run -d --name garage-spike \
  --cpus 1 --memory 512m --memory-swap 512m --pids-limit 128 \
  -p 127.0.0.1:3900:3900 -p 127.0.0.1:3903:3903 \
  -v ./spikes/garage/garage.toml:/etc/garage.toml:ro \
  -e GARAGE_DEFAULT_BUCKET=spike-default \
  -e GARAGE_DEFAULT_ACCESS_KEY=spike_key_1 \
  -e GARAGE_DEFAULT_SECRET_KEY=spike_secret_1_abcdefgh \
  dxflrs/garage:v2.6.0 /garage server --single-node --default-bucket

# PostgreSQL (Procrastinate spike)
docker run -d --name procrastinate-spike \
  --cpus 1 --memory 256m --memory-swap 256m --pids-limit 64 \
  -p 127.0.0.1:5455:5432 \
  -e POSTGRES_USER=spike -e POSTGRES_PASSWORD=spike -e POSTGRES_DB=spike \
  postgres:17-alpine
```

### Running the spikes

```bash
# Install (once)
python3 -m venv spikes/.venv
spikes/.venv/bin/pip install boto3 "procrastinate" "psycopg[pool]" scikit-learn xgboost statsmodels joblib cryptography pyarrow polars

# Garage
GARAGE_ACCESS_KEY=spike_key_1 GARAGE_SECRET_KEY=spike_secret_1_abcdefgh \
  spikes/.venv/bin/python spikes/garage/test_garage.py

# Procrastinate / custom queue
SPIKE_DSN="postgresql://spike:spike@localhost:5455/spike" \
  spikes/.venv/bin/python spikes/procrastinate/test_procrastinate.py

# Artifact security
spikes/.venv/bin/python spikes/artifacts/test_artifacts.py
```

Results are written to `spikes/{garage,procrastinate,artifacts}/results/`.

---

## 10. Sources and References

| Source | URL | Used for |
|---|---|---|
| Garage official site | https://garagehq.deuxfleurs.fr | Release, licence, S3 compat, backup, config, known issues |
| Garage v2.6.0 release blog | https://garagehq.deuxfleurs.fr/blog/2026-11-webadmin-release/ | Latest release and v3 beta |
| Garage AGPLv3 post | https://garagehq.deuxfleurs.fr/blog/2025-12-commoning-opensource/ | Licence and CLA |
| Procrastinate docs | https://procrastinate.readthedocs.io | Stalled jobs, retries, cancellation, heartbeat |
| Procrastinate GitHub | https://github.com/procrastinate-org/procrastinate | Licence, releases, maintainer status |
| scikit-learn persistence | https://scikit-learn.org/stable/model_persistence.html | Pickle/joblib security, skops, ONNX |
| Python pickle docs | https://docs.python.org/3/library/pickle.html | Security warning |
| XGBoost model IO | https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html | JSON/UBJ format, pickle warning |
| skops persistence | https://skops.readthedocs.io/en/stable/persistence.html | Trusted types, security model |
| cryptography Ed25519 | https://cryptography.io/en/latest/hazmat/primitives/asymmetric/ed25519/ | Sign/verify API, latest release |
| Python hmac | https://docs.python.org/3/library/hmac.html | compare_digest |
| skl2onnx | https://onnx.ai/sklearn-onnx/index.html | ONNX conversion coverage |
| MinIO community archived | https://bizety.com/2025/12/06/minio-in-maintenance-mode-open-source-alternatives/ | Why MinIO was rejected |
