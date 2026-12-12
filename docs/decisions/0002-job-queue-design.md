# 0002: Postgres job queue and worker design (Phase 2)

Built from the spike in `spikes/procrastinate` and the report's section 3.

## Guarantees
- **At-least-once delivery.** A job can run more than once (worker crash, retry), so
  everything is designed to be safe to repeat.
- **Claim:** `UPDATE ... WHERE id = (SELECT ... FOR UPDATE SKIP LOCKED)` in one short
  transaction, which also inserts the `job_runs` row. Concurrent workers never get the
  same job (test: 6 threads, 30 jobs).
- **No open transaction while a job runs.** Every queue call uses its own short
  autocommit connection (test checks `pg_stat_activity`).
- **Compare-and-set completion:** `UPDATE ... WHERE id=? AND attempts=? AND status='doing'`.
  A late attempt that wakes up after being replaced gets `False` and its output is deleted.
- **Attempt-scoped output:** each attempt writes to `jobs/<id>/attempt-<n>/`.
- **The database decides which output counts.** `jobs.output_key` names the winning
  attempt folder; the API finds a model through that, so there is no separate
  "publish" step that could be interrupted half way. (Phase 6 builds `model_versions`
  on the same idea.)

## Failure handling
| Event | What happens |
|---|---|
| Child raises / crashes | Attempt marked failed; job returns to `todo` until `max_attempts`, then `failed` |
| Bad input (`PermanentTaskError`, exit code 2) | Fails immediately, no retry |
| Child killed by a signal (e.g. OOM kill) | Recorded as "killed by signal N (possibly out of memory)" |
| Worker `kill -9` | Heartbeat goes stale; any worker's sweeper requeues the job; the attempt folder is deleted |
| Orphaned child after worker death | Watchdog thread exits the child when its parent pid changes |
| Worker finds its lease gone (job swept) | Kills its child and touches nothing in the DB |
| Cancel | Queued job: cancelled at once. Running: flag seen on next heartbeat -> SIGTERM -> SIGKILL after a grace period |

## Choices and trade-offs
- **Training in a child process**, not the worker: CPU-bound work must not block the
  heartbeat, and a crash or OOM kills only the child.
- **Sweeper runs inside every worker** (idempotent SQL), so there is no separate service
  to forget to run. Rule: `stale_seconds` must be well above `heartbeat_interval`.
- **Cancel latency** is up to one heartbeat interval (5 s by default).
- **`sleep` task** is a deliberate diagnostic task used by tests and the failure demo.

## Known limits
- A permanently dead cluster of workers leaves jobs `doing` until a worker starts again.
- Throughput ceiling is far below Redis/Celery; fine for this scale (see the report).
- Attempt folders of a worker that died *and* whose job was already finished by another
  attempt are cleaned only by the sweeper pass that detects the stall.
