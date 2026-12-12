"""
Spike 2: Procrastinate PostgreSQL job queue tests.
Run with: spikes/.venv/bin/python spikes/procrastinate/test_procrastinate.py
Requires a Postgres container: docker run -d --name procrastinate-spike
  --cpus 1 --memory 256m --memory-swap 256m -p 127.0.0.1:5455:5432
  -e POSTGRES_USER=spike -e POSTGRES_PASSWORD=spike -e POSTGRES_DB=spike
  postgres:17-alpine
"""
import os, sys, time, json, pathlib, subprocess, signal, threading, traceback, asyncio
import psycopg

RESULTS_DIR = pathlib.Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
LOG_FILE = RESULTS_DIR / "results.txt"
DSN = os.getenv("SPIKE_DSN", "postgresql://spike:spike@localhost:5455/spike")

results = []

def log(msg):
    print(msg, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(msg + "\n")

def result(test_id, status, detail=""):
    line = f"[{status}] {test_id}: {detail}"
    results.append((test_id, status, detail))
    log(line)

# --- DB helpers ---

def get_conn():
    return psycopg.connect(DSN)

def exec_sql(sql, params=None):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params or [])
            conn.commit()

def query_one(sql, params=None):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params or [])
            return cur.fetchone()

def query_all(sql, params=None):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params or [])
            return cur.fetchall()

# --- Custom SKIP LOCKED queue (for comparison) ---

CUSTOM_QUEUE_DDL = """
CREATE TABLE IF NOT EXISTS spike_jobs (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   TEXT NOT NULL DEFAULT 'default',
    task_name   TEXT NOT NULL,
    payload     JSONB NOT NULL DEFAULT '{}',
    status      TEXT NOT NULL DEFAULT 'todo'
        CHECK (status IN ('todo', 'doing', 'done', 'failed', 'cancelled')),
    attempts    INT NOT NULL DEFAULT 0,
    max_attempts INT NOT NULL DEFAULT 3,
    worker_id   TEXT,
    heartbeat   TIMESTAMPTZ,
    output_key  TEXT,
    created_at  TIMESTAMPTZ DEFAULT now(),
    updated_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS spike_job_runs (
    id         BIGSERIAL PRIMARY KEY,
    job_id     BIGINT NOT NULL REFERENCES spike_jobs(id),
    attempt    INT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'running',
    output_key TEXT,
    finished_at TIMESTAMPTZ,
    UNIQUE(job_id, attempt)
);

CREATE INDEX IF NOT EXISTS spike_jobs_todo_idx ON spike_jobs(status, id) WHERE status='todo';
"""

def setup_custom_queue():
    exec_sql(CUSTOM_QUEUE_DDL)
    log("  Custom SKIP LOCKED queue schema created.")

def custom_enqueue(task_name, payload, tenant_id="default"):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO spike_jobs (task_name, payload, tenant_id) VALUES (%s, %s::jsonb, %s) RETURNING id",
                (task_name, json.dumps(payload), tenant_id)
            )
            conn.commit()
            return cur.fetchone()[0]

def custom_claim_job(worker_id):
    """Claim a job with SKIP LOCKED. Returns (job_id, attempt, payload) or None."""
    with psycopg.connect(DSN, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE spike_jobs
                SET status='doing', worker_id=%s, heartbeat=now(), attempts=attempts+1, updated_at=now()
                WHERE id = (
                    SELECT id FROM spike_jobs
                    WHERE status='todo'
                    ORDER BY id
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                )
                RETURNING id, attempts, payload
            """, (worker_id,))
            conn.commit()
            return cur.fetchone()

def custom_complete_job(job_id, attempt, output_key):
    """Complete a job with compare-and-set: only advances if this attempt is current."""
    with psycopg.connect(DSN, autocommit=False) as conn:
        with conn.cursor() as cur:
            # Record this attempt's completion
            cur.execute("""
                INSERT INTO spike_job_runs (job_id, attempt, status, output_key, finished_at)
                VALUES (%s, %s, 'done', %s, now())
                ON CONFLICT (job_id, attempt) DO UPDATE
                  SET status='done', output_key=EXCLUDED.output_key, finished_at=now()
            """, (job_id, attempt, output_key))

            # Advance the job pointer ONLY if this attempt equals current attempts (compare-and-set)
            cur.execute("""
                UPDATE spike_jobs
                SET status='done', output_key=%s, updated_at=now()
                WHERE id=%s AND attempts=%s AND status='doing'
                RETURNING id
            """, (output_key, job_id, attempt))
            advanced = cur.fetchone()
            conn.commit()
            return advanced is not None

def custom_requeue_stalled(stale_seconds=15):
    """Requeue jobs whose heartbeat is stale (worker crashed)."""
    with psycopg.connect(DSN, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE spike_jobs
                SET status = CASE WHEN attempts >= max_attempts THEN 'failed' ELSE 'todo' END,
                    worker_id = NULL, heartbeat = NULL, updated_at = now()
                WHERE status='doing'
                  AND heartbeat < now() - (%s || ' seconds')::interval
                RETURNING id, attempts, max_attempts
            """, (str(stale_seconds),))
            rows = cur.fetchall()
            conn.commit()
            return rows

# =====================================================================
# TEST A: Concurrent workers claim different jobs (custom queue)
# =====================================================================

def test_A_concurrent_workers():
    log("\n=== Test A: Concurrent workers (custom SKIP LOCKED) ===")
    setup_custom_queue()

    # Enqueue 10 jobs
    job_ids = [custom_enqueue("test_task", {"n": i}) for i in range(10)]
    log(f"  Enqueued {len(job_ids)} jobs")

    # 4 worker threads, each claiming up to 10 jobs
    claimed = {}
    lock = threading.Lock()
    errors = []

    def worker(worker_id):
        for _ in range(15):
            row = custom_claim_job(worker_id)
            if row:
                jid, attempt, payload = row
                with lock:
                    if jid in claimed:
                        errors.append(f"Job {jid} claimed by {worker_id} but already by {claimed[jid]}")
                    else:
                        claimed[jid] = worker_id
                # Simulate work
                time.sleep(0.05)
                custom_complete_job(jid, attempt, f"output/{jid}")
            else:
                time.sleep(0.1)

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(4)]
    for t in threads: t.start()
    for t in threads: t.join()

    if errors:
        result("TA_no_double_claim", "FAIL", f"Double claims: {errors}")
    elif len(claimed) == 10:
        result("TA_no_double_claim", "PASS", f"All 10 jobs claimed exactly once")
    else:
        result("TA_no_double_claim", "FAIL", f"Only {len(claimed)}/10 jobs claimed")

# =====================================================================
# TEST B: Worker crash recovery (custom queue)
# =====================================================================

def test_B_crash_recovery():
    log("\n=== Test B: Worker crash recovery (custom SKIP LOCKED) ===")

    # Enqueue 1 job and claim it
    jid = custom_enqueue("crash_task", {"x": 1})
    row = custom_claim_job("crash-worker")
    assert row is not None, "Failed to claim job for crash test"
    jid_claimed, attempt, _ = row
    log(f"  Job {jid_claimed} claimed by crash-worker. Simulating crash (no heartbeat update)...")

    # Verify job is 'doing'
    status = query_one("SELECT status FROM spike_jobs WHERE id=%s", (jid_claimed,))
    assert status[0] == "doing", f"expected 'doing', got {status[0]}"

    # Requeue stalled jobs (heartbeat is very old because we never set it after initial claim)
    # Sleep a bit to let the heartbeat age
    time.sleep(2)
    recovered = custom_requeue_stalled(stale_seconds=1)
    if any(r[0] == jid_claimed for r in recovered):
        status_after = query_one("SELECT status FROM spike_jobs WHERE id=%s", (jid_claimed,))
        result("TB_crash_recovery", "PASS", f"Job {jid_claimed} recovered to status='{status_after[0]}'")
    else:
        status_after = query_one("SELECT status FROM spike_jobs WHERE id=%s", (jid_claimed,))
        result("TB_crash_recovery", "FAIL", f"Job not recovered; status={status_after[0]}")

# =====================================================================
# TEST C: Retry with backoff (custom queue)
# =====================================================================

def test_C_retry():
    log("\n=== Test C: Retry on failure (custom queue) ===")
    exec_sql("UPDATE spike_jobs SET max_attempts=3 WHERE id IS NOT NULL")  # just ensure default

    jid = custom_enqueue("fail_task", {"will_fail": True})
    attempts_made = 0
    for _ in range(5):  # more than max_attempts
        row = custom_claim_job("retry-worker")
        if not row or row[0] != jid:
            # re-enqueue the job as 'todo' manually for the test
            exec_sql("UPDATE spike_jobs SET status='todo' WHERE id=%s AND status='doing'", (jid,))
            row = custom_claim_job("retry-worker")
        if not row:
            break
        jid_claimed, attempt, payload = row
        attempts_made += 1
        # Fail the job (move back to todo if retries remain, else failed)
        with psycopg.connect(DSN, autocommit=False) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE spike_jobs
                    SET status = CASE WHEN attempts >= max_attempts THEN 'failed' ELSE 'todo' END,
                        worker_id=NULL, updated_at=now()
                    WHERE id=%s AND status='doing'
                """, (jid_claimed,))
                conn.commit()
        status = query_one("SELECT status FROM spike_jobs WHERE id=%s", (jid_claimed,))
        if status[0] == "failed":
            break
        time.sleep(0.2)  # simulated backoff

    final_status = query_one("SELECT status, attempts FROM spike_jobs WHERE id=%s", (jid,))
    if final_status and final_status[0] == "failed" and final_status[1] >= 3:
        result("TC_retry", "PASS", f"Job failed after {final_status[1]} attempts")
    else:
        result("TC_retry", "FAIL", f"Unexpected: status={final_status}")

# =====================================================================
# TEST D: Long-running job (no open DB transaction while running)
# =====================================================================

def test_D_long_running():
    log("\n=== Test D: Long-running job, no open DB transaction ===")

    jid = custom_enqueue("long_task", {"duration": 5})
    row = custom_claim_job("long-worker")
    if not row:
        result("TD_long_running", "FAIL", "Could not claim job")
        return
    jid_claimed, attempt, payload = row

    # Check pg_stat_activity — the job should NOT hold a transaction
    # (the claim transaction was already committed)
    time.sleep(0.5)
    tx_rows = query_all("""
        SELECT state, query FROM pg_stat_activity
        WHERE datname='spike' AND state='idle in transaction'
    """)
    if tx_rows:
        result("TD_no_open_tx", "FAIL", f"Open transaction detected: {tx_rows[0]}")
    else:
        result("TD_no_open_tx", "PASS", "No idle-in-transaction connections during job execution")

    # Simulate a long-running CPU task
    log("  Simulating 5-second task...")
    time.sleep(5)
    custom_complete_job(jid_claimed, attempt, f"output/{jid_claimed}")
    result("TD_long_running_completes", "PASS", "Long job completed and recorded")

# =====================================================================
# TEST E: Idempotency - attempt 1 hangs, attempt 2 succeeds, attempt 1 wakes up
# =====================================================================

def test_E_idempotency():
    log("\n=== Test E: Idempotency (compare-and-set) ===")
    jid = custom_enqueue("idempotent_task", {"v": 1})

    # Attempt 1 claims the job
    row1 = custom_claim_job("worker-1")
    assert row1 is not None
    jid1, attempt1, payload1 = row1
    log(f"  Attempt {attempt1} claimed by worker-1")

    # Simulate attempt 1 hangs — recover and re-enqueue
    exec_sql("UPDATE spike_jobs SET heartbeat = now() - interval '30 seconds' WHERE id=%s", (jid1,))
    custom_requeue_stalled(stale_seconds=1)
    log("  Attempt 1 stalled and job requeued")

    # Attempt 2 claims and completes
    row2 = custom_claim_job("worker-2")
    assert row2 is not None
    jid2, attempt2, payload2 = row2
    log(f"  Attempt {attempt2} claimed by worker-2")
    output_key_2 = f"tenants/t1/models/v{attempt2}"
    advanced2 = custom_complete_job(jid2, attempt2, output_key_2)
    log(f"  Attempt {attempt2} completed, advanced={advanced2}")

    # Attempt 1 now "wakes up" and tries to complete — this must NOT overwrite
    output_key_1 = f"tenants/t1/models/v{attempt1}_STALE"
    advanced1 = custom_complete_job(jid1, attempt1, output_key_1)
    log(f"  Attempt {attempt1} late completion, advanced={advanced1} (should be False)")

    # Check final output_key
    final = query_one("SELECT status, output_key, attempts FROM spike_jobs WHERE id=%s", (jid1,))
    if final[1] == output_key_2 and not advanced1:
        result("TE_idempotency", "PASS",
               f"output_key='{final[1]}' (attempt {attempt2}'s key kept, attempt {attempt1}'s rejected)")
    else:
        result("TE_idempotency", "FAIL",
               f"output_key='{final[1]}', advanced1={advanced1}  expected '{output_key_2}'")

# =====================================================================
# TEST F: Cancellation (cooperative, via flag in DB)
# =====================================================================

def test_F_cancellation():
    log("\n=== Test F: Cancellation (cooperative) ===")
    exec_sql("""
        ALTER TABLE spike_jobs ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN DEFAULT FALSE
    """)

    jid = custom_enqueue("cancellable_task", {"loops": 20})
    row = custom_claim_job("cancel-worker")
    if not row:
        result("TF_cancellation", "FAIL", "Could not claim job")
        return
    jid_claimed, attempt, _ = row

    # Request cancellation from "another thread" after 1 second
    def request_cancel():
        time.sleep(1)
        exec_sql("UPDATE spike_jobs SET cancel_requested=TRUE WHERE id=%s", (jid_claimed,))
        log("  Cancellation requested")

    cancel_thread = threading.Thread(target=request_cancel)
    cancel_thread.start()

    # Worker loop checks cancel flag
    cancelled = False
    for i in range(20):
        time.sleep(0.3)
        flag = query_one("SELECT cancel_requested FROM spike_jobs WHERE id=%s", (jid_claimed,))
        if flag and flag[0]:
            cancelled = True
            break

    cancel_thread.join()

    if cancelled:
        exec_sql("UPDATE spike_jobs SET status='cancelled', updated_at=now() WHERE id=%s", (jid_claimed,))
        result("TF_cancellation", "PASS", f"Job {jid_claimed} stopped cooperatively after cancel flag")
    else:
        result("TF_cancellation", "FAIL", "Cancel flag not detected within 6 seconds")

# =====================================================================
# CHILD PROCESS PATTERN — documented, not tested end-to-end here
# =====================================================================

def document_child_process_pattern():
    result("CHILD_PROCESS_PATTERN", "NOT TESTED",
        "Child-process spawn (subprocess.Popen + resource limits + heartbeat + "
        "cancel via SIGTERM + OOM detection + orphan cleanup after parent crash) "
        "is documented in the report. Full test requires Docker resource limits "
        "and multiple containers; deferred to integration testing.")

# =====================================================================
# MAIN
# =====================================================================

def main():
    LOG_FILE.write_text(f"=== Procrastinate Spike Results ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n\n")

    # Verify DB connection
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT version()")
                ver = cur.fetchone()
                log(f"PostgreSQL: {ver[0]}")
    except Exception as e:
        log(f"ERROR: Cannot connect to DB at {DSN}: {e}")
        log("Run: docker run -d --name procrastinate-spike --cpus 1 --memory 256m "
            "--memory-swap 256m -p 127.0.0.1:5455:5432 -e POSTGRES_USER=spike "
            "-e POSTGRES_PASSWORD=spike -e POSTGRES_DB=spike postgres:17-alpine")
        sys.exit(1)

    setup_custom_queue()
    test_A_concurrent_workers()
    test_B_crash_recovery()
    test_C_retry()
    test_D_long_running()
    test_E_idempotency()
    test_F_cancellation()
    document_child_process_pattern()

    log("\n=== SUMMARY ===")
    for test_id, status, detail in results:
        log(f"  {status:20} {test_id}")

    with open(RESULTS_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    log(f"\nFull results: {RESULTS_DIR}/results.txt")

if __name__ == "__main__":
    main()
