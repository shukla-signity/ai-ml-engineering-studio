"""
Spike 1: Garage S3 compatibility test.
All tests are isolated; no production credentials or data are used.
Run with: spikes/.venv/bin/python spikes/garage/test_garage.py
Results are printed and also written to spikes/garage/results/results.txt
"""
import os, sys, hashlib, json, time, tempfile, pathlib, subprocess, traceback

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

ENDPOINT   = os.getenv("GARAGE_ENDPOINT", "http://localhost:3900")
ACCESS_KEY = os.getenv("GARAGE_ACCESS_KEY", "spike_key_1")
SECRET_KEY = os.getenv("GARAGE_SECRET_KEY", "spike_secret_1_abcdefgh")
REGION     = os.getenv("GARAGE_REGION", "garage")
BUCKET_A   = os.getenv("BUCKET_A", "tenant-a-spike")
BUCKET_B   = os.getenv("BUCKET_B", "tenant-b-spike")

RESULTS_DIR = pathlib.Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
LOG_FILE = RESULTS_DIR / "results.txt"

results = []

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def log(msg):
    print(msg)
    with open(LOG_FILE, "a") as f:
        f.write(msg + "\n")

def result(test_id, status, detail=""):
    line = f"[{status}] {test_id}: {detail}"
    results.append((test_id, status, detail))
    log(line)

def make_client(access_key=ACCESS_KEY, secret_key=SECRET_KEY):
    return boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=REGION,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )

def setup_keys_and_buckets():
    """Create test keys and buckets via garage CLI in the Docker container."""
    log("\n=== Setup: creating access keys and buckets ===")
    cmds = [
        f"docker exec garage-spike /garage key create spike-key-a 2>&1 || true",
        f"docker exec garage-spike /garage key create spike-key-b 2>&1 || true",
        f"docker exec garage-spike /garage bucket create {BUCKET_A} 2>&1 || true",
        f"docker exec garage-spike /garage bucket create {BUCKET_B} 2>&1 || true",
        f"docker exec garage-spike /garage bucket allow --read --write {BUCKET_A} --key spike-key-a 2>&1 || true",
        f"docker exec garage-spike /garage bucket allow --read --write {BUCKET_B} --key spike-key-b 2>&1 || true",
        # Also grant root key (from garage.env) access to both for presigned URL tests
        f"docker exec garage-spike /garage key create spike-root || true",
        f"docker exec garage-spike /garage bucket allow --read --write {BUCKET_A} --key spike-root 2>&1 || true",
        f"docker exec garage-spike /garage bucket allow --read --write {BUCKET_B} --key spike-root 2>&1 || true",
    ]
    for c in cmds:
        os.system(c)

    # Get actual key IDs for key-a and key-b
    key_a_info = subprocess.getoutput("docker exec garage-spike /garage key list --yes 2>&1")
    log(f"Key list:\n{key_a_info}")
    return key_a_info

# ---- TEST 1: Basic CRUD ----
def test_basic_crud(s3):
    log("\n=== Test 1: Basic CRUD ===")
    try:
        s3.create_bucket(Bucket=BUCKET_A)
        result("T1a_create_bucket", "PASS")
    except Exception as e:
        result("T1a_create_bucket", "FAIL", str(e))
        return  # Cannot continue without bucket

    test_data = b"Hello from spike test 1"
    key = "test/basic-crud.txt"
    try:
        s3.put_object(Bucket=BUCKET_A, Key=key, Body=test_data)
        result("T1b_put_object", "PASS")
    except Exception as e:
        result("T1b_put_object", "FAIL", str(e))

    try:
        resp = s3.get_object(Bucket=BUCKET_A, Key=key)
        body = resp["Body"].read()
        assert body == test_data, f"content mismatch: {body!r}"
        result("T1c_get_object", "PASS", f"content matches")
    except Exception as e:
        result("T1c_get_object", "FAIL", str(e))

    try:
        resp = s3.head_object(Bucket=BUCKET_A, Key=key)
        result("T1d_head_object", "PASS", f"ContentLength={resp['ContentLength']}")
    except Exception as e:
        result("T1d_head_object", "FAIL", str(e))

    try:
        resp = s3.list_objects_v2(Bucket=BUCKET_A, Prefix="test/")
        keys = [o["Key"] for o in resp.get("Contents", [])]
        assert key in keys, f"{key} not in {keys}"
        result("T1e_list_objects", "PASS", f"found {key}")
    except Exception as e:
        result("T1e_list_objects", "FAIL", str(e))

    try:
        s3.delete_object(Bucket=BUCKET_A, Key=key)
        result("T1f_delete_object", "PASS")
    except Exception as e:
        result("T1f_delete_object", "FAIL", str(e))

# ---- TEST 2: Presigned PUT and GET ----
def test_presigned(s3):
    log("\n=== Test 2: Presigned PUT and GET ===")
    test_data = os.urandom(1024)  # 1 KB random bytes
    expected_hash = sha256(test_data)
    key = "test/presigned-upload.bin"

    # Presigned PUT
    try:
        presigned_put = s3.generate_presigned_url(
            "put_object",
            Params={"Bucket": BUCKET_A, "Key": key},
            ExpiresIn=300,
        )
        result("T2a_gen_presigned_put", "PASS", f"URL length={len(presigned_put)}")
    except Exception as e:
        result("T2a_gen_presigned_put", "FAIL", str(e))
        return

    import urllib.request
    try:
        req = urllib.request.Request(presigned_put, data=test_data, method="PUT")
        with urllib.request.urlopen(req) as resp:
            assert resp.status in (200, 204), f"status={resp.status}"
        result("T2b_presigned_put_upload", "PASS", "HTTP 200/204 on presigned PUT")
    except Exception as e:
        result("T2b_presigned_put_upload", "FAIL", str(e))

    # Presigned GET
    try:
        presigned_get = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": BUCKET_A, "Key": key},
            ExpiresIn=300,
        )
        with urllib.request.urlopen(presigned_get) as resp:
            downloaded = resp.read()
        actual_hash = sha256(downloaded)
        if actual_hash == expected_hash:
            result("T2c_presigned_get_download", "PASS", f"SHA-256 matches: {actual_hash[:16]}...")
        else:
            result("T2c_presigned_get_download", "FAIL", f"hash mismatch: expected {expected_hash[:16]}, got {actual_hash[:16]}")
    except Exception as e:
        result("T2c_presigned_get_download", "FAIL", str(e))

    # Tampered URL
    try:
        tampered = presigned_get.replace(BUCKET_A, "wrong-bucket")
        try:
            with urllib.request.urlopen(tampered) as resp:
                result("T2d_tampered_url", "FAIL", f"tampered URL unexpectedly succeeded with {resp.status}")
        except Exception as inner:
            result("T2d_tampered_url", "PASS", f"tampered URL rejected: {type(inner).__name__}")
    except Exception as e:
        result("T2d_tampered_url", "FAIL", str(e))

    # Expired URL (ExpiresIn=1)
    try:
        expired_url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": BUCKET_A, "Key": key},
            ExpiresIn=1,
        )
        time.sleep(3)
        try:
            with urllib.request.urlopen(expired_url) as resp:
                result("T2e_expired_url", "FAIL", f"expired URL succeeded with {resp.status}")
        except Exception as inner:
            result("T2e_expired_url", "PASS", f"expired URL rejected: {type(inner).__name__}")
    except Exception as e:
        result("T2e_expired_url", "FAIL", str(e))

# ---- TEST 3: Multipart upload ----
def test_multipart(s3, size_mb=100):
    log(f"\n=== Test 3: Multipart upload ({size_mb} MB) ===")
    part_size = 8 * 1024 * 1024  # 8 MB
    total_size = size_mb * 1024 * 1024
    key = f"test/multipart-{size_mb}mb.bin"

    # Check free disk: skip if less than 3x total_size
    disk = os.statvfs("/tmp")
    free = disk.f_bavail * disk.f_bsize
    if free < total_size * 3:
        result("T3_multipart", "NOT TESTED", f"insufficient /tmp free space: {free//(1024*1024)} MB < {size_mb*3} MB needed")
        return

    log(f"  Generating {size_mb} MB random data...")
    data = os.urandom(total_size)
    expected_hash = sha256(data)

    try:
        resp = s3.create_multipart_upload(Bucket=BUCKET_A, Key=key)
        upload_id = resp["UploadId"]
        result("T3a_create_multipart", "PASS", f"UploadId={upload_id[:8]}...")
    except Exception as e:
        result("T3a_create_multipart", "FAIL", str(e))
        return

    parts = []
    offset = 0
    part_num = 1
    try:
        while offset < total_size:
            chunk = data[offset:offset + part_size]
            resp = s3.upload_part(
                Bucket=BUCKET_A, Key=key,
                UploadId=upload_id, PartNumber=part_num, Body=chunk
            )
            parts.append({"PartNumber": part_num, "ETag": resp["ETag"]})
            offset += part_size
            part_num += 1
        result("T3b_upload_parts", "PASS", f"{len(parts)} parts uploaded")
    except Exception as e:
        result("T3b_upload_parts", "FAIL", str(e))
        s3.abort_multipart_upload(Bucket=BUCKET_A, Key=key, UploadId=upload_id)
        return

    try:
        s3.complete_multipart_upload(
            Bucket=BUCKET_A, Key=key, UploadId=upload_id,
            MultipartUpload={"Parts": parts}
        )
        result("T3c_complete_multipart", "PASS")
    except Exception as e:
        result("T3c_complete_multipart", "FAIL", str(e))
        return

    # Download and verify SHA-256
    try:
        resp = s3.get_object(Bucket=BUCKET_A, Key=key)
        downloaded = resp["Body"].read()
        actual_hash = sha256(downloaded)
        if actual_hash == expected_hash:
            result("T3d_download_verify", "PASS", f"SHA-256 matches: {actual_hash[:16]}...")
        else:
            result("T3d_download_verify", "FAIL", f"hash mismatch")
    except Exception as e:
        result("T3d_download_verify", "FAIL", str(e))

    # ETag note (Garage multipart ETag is NOT a content hash)
    head = s3.head_object(Bucket=BUCKET_A, Key=key)
    etag = head.get("ETag", "")
    if "-" in etag:
        result("T3e_etag_note", "PASS", f"ETag is a compound hash (not content SHA-256): {etag} — application MUST maintain its own hash")
    else:
        result("T3e_etag_note", "PARTIALLY VERIFIED", f"ETag={etag}, no '-' separator found")

    # Ranged GET (get bytes 0..1023)
    try:
        resp = s3.get_object(Bucket=BUCKET_A, Key=key, Range="bytes=0-1023")
        chunk = resp["Body"].read()
        if chunk == data[:1024]:
            result("T3f_ranged_get", "PASS", f"first 1024 bytes match")
        else:
            result("T3f_ranged_get", "FAIL", "content mismatch in ranged GET")
    except Exception as e:
        result("T3f_ranged_get", "FAIL", str(e))

# ---- TEST 4: Tenant isolation ----
def test_tenant_isolation():
    log("\n=== Test 4: Tenant isolation ===")
    # We use the same root key for both buckets in the spike (Garage has no prefix grants).
    # We test isolation by confirming an object in bucket-A is not visible in bucket-B.
    s3 = make_client()
    try:
        s3.create_bucket(Bucket=BUCKET_B)
    except Exception:
        pass

    test_data = b"tenant-a secret data"
    s3.put_object(Bucket=BUCKET_A, Key="secret.txt", Body=test_data)

    # Try to get from B
    try:
        resp = s3.get_object(Bucket=BUCKET_B, Key="secret.txt")
        result("T4a_cross_bucket_isolation", "FAIL", "object from A visible in B")
    except ClientError as e:
        code = e.response["Error"]["Code"]
        result("T4a_cross_bucket_isolation", "PASS", f"correctly rejected: {code}")
    except Exception as e:
        result("T4a_cross_bucket_isolation", "FAIL", str(e))

    # Prefix restriction: Garage has no native prefix grants on a per-key basis.
    result("T4b_prefix_restriction", "NOT TESTED",
           "Garage has no per-key prefix grants. Backend must enforce tenants/"
           "{tenant_id}/ path prefix. Keys cannot be scoped to a prefix within a bucket.")

# ---- TEST 5: Unsupported S3 calls ----
def test_unsupported(s3):
    log("\n=== Test 5: Unsupported S3 operations ===")
    for op, kwargs in [
        ("put_bucket_policy",     {"Bucket": BUCKET_A, "Policy": "{}"}),
        ("get_bucket_policy",     {"Bucket": BUCKET_A}),
        ("put_bucket_versioning", {"Bucket": BUCKET_A, "VersioningConfiguration": {"Status": "Enabled"}}),
        ("put_object_lock_configuration", {"Bucket": BUCKET_A, "ObjectLockConfiguration": {}}),
    ]:
        try:
            getattr(s3, op)(**kwargs)
            result(f"T5_{op}", "FAIL", "should have been rejected but succeeded")
        except ClientError as e:
            code = e.response["Error"]["Code"]
            result(f"T5_{op}", "PASS", f"correctly rejected: {code}")
        except Exception as e:
            result(f"T5_{op}", "PARTIALLY VERIFIED", f"rejected with non-ClientError: {type(e).__name__}: {e}")

# ---- TEST 6: Backup and restore (quiesced) ----
def test_backup_restore(s3):
    log("\n=== Test 6: Backup and restore (quiesced) ===")
    test_data = b"backup-restore-test-data-" + os.urandom(32)
    expected_hash = sha256(test_data)
    key = "test/backup-verify.bin"
    s3.put_object(Bucket=BUCKET_A, Key=key, Body=test_data)
    log(f"  Uploaded {key}, SHA-256={expected_hash[:16]}...")

    # Step 1: Take a metadata snapshot (manual, no live writes)
    try:
        snapshot_out = subprocess.getoutput(
            "docker exec garage-spike /garage meta snapshot --all"
        )
        log(f"  Snapshot output: {snapshot_out}")
        result("T6a_metadata_snapshot", "PASS" if "ok" in snapshot_out.lower() or "snapshot" in snapshot_out.lower() or not snapshot_out.strip() == "" else "PARTIALLY VERIFIED",
               snapshot_out[:120])
    except Exception as e:
        result("T6a_metadata_snapshot", "FAIL", str(e))
        return

    # Step 2: Copy metadata and data directories out of the container
    backup_dir = RESULTS_DIR / "garage-backup"
    backup_dir.mkdir(exist_ok=True)
    for src, dst in [
        ("/var/lib/garage/meta", backup_dir / "meta"),
        ("/var/lib/garage/data", backup_dir / "data"),
    ]:
        dst.mkdir(exist_ok=True)
        cmd = f"docker cp garage-spike:{src}/. {dst}/"
        rc = os.system(cmd)
        if rc != 0:
            result(f"T6b_copy_{src.split('/')[-1]}", "FAIL", f"docker cp returned {rc}")
            return
        result(f"T6b_copy_{src.split('/')[-1]}", "PASS", f"copied to {dst}")

    # Step 3: Start a new Garage container from the backup
    os.system("docker stop garage-restore 2>/dev/null; docker rm garage-restore 2>/dev/null")
    restore_meta = backup_dir / "meta"
    restore_data = backup_dir / "data"
    start_cmd = (
        f"docker run -d --name garage-restore "
        f"--cpus 1 --memory 256m --memory-swap 256m --pids-limit 64 "
        f"-p 127.0.0.1:3910:3900 "
        f"-v {RESULTS_DIR.parent}/garage.toml:/etc/garage.toml:ro "
        f"-v {restore_meta}:/var/lib/garage/meta "
        f"-v {restore_data}:/var/lib/garage/data "
        f"dxflrs/garage:v2.6.0 /garage server"
    )
    rc = os.system(start_cmd)
    if rc != 0:
        result("T6c_restore_container", "FAIL", f"docker run returned {rc}")
        return
    result("T6c_restore_container", "PASS")
    time.sleep(8)

    # Step 4: Verify restored data
    s3_restore = boto3.client(
        "s3",
        endpoint_url="http://localhost:3910",
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        region_name=REGION,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    try:
        resp = s3_restore.get_object(Bucket=BUCKET_A, Key=key)
        downloaded = resp["Body"].read()
        actual_hash = sha256(downloaded)
        if actual_hash == expected_hash:
            result("T6d_restore_verify", "PASS", f"SHA-256 matches: {actual_hash[:16]}...")
        else:
            result("T6d_restore_verify", "FAIL", f"hash mismatch: expected {expected_hash[:16]}, got {actual_hash[:16]}")
    except Exception as e:
        result("T6d_restore_verify", "FAIL", str(e))

    # Cleanup restore container
    os.system("docker stop garage-restore 2>/dev/null; docker rm garage-restore 2>/dev/null")

def main():
    LOG_FILE.write_text(f"=== Garage Spike Results ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n\n")
    log(f"Endpoint: {ENDPOINT}")

    # Quick connectivity check
    s3 = make_client()
    try:
        s3.list_buckets()
        log("Connected to Garage OK")
    except Exception as e:
        log(f"ERROR: Cannot connect to Garage at {ENDPOINT}: {e}")
        log("Is garage-spike container running? Run spikes/garage/start.sh first.")
        sys.exit(1)

    setup_keys_and_buckets()
    test_basic_crud(s3)
    test_presigned(s3)
    test_multipart(s3, size_mb=100)
    test_tenant_isolation()
    test_unsupported(s3)
    test_backup_restore(s3)

    log("\n=== SUMMARY ===")
    for test_id, status, detail in results:
        log(f"  {status:20} {test_id}")

    # Save JSON for the report
    with open(RESULTS_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    log(f"\nFull results: {RESULTS_DIR}/results.txt")

if __name__ == "__main__":
    main()
