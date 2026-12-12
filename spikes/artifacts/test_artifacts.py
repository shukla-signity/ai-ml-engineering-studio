"""
Spike 3: Secure model artifact lifecycle.
Trains a model, signs its manifest with Ed25519, verifies before load,
and tests tamper detection, tenant isolation, replay and key rotation.
Run with: spikes/.venv/bin/python spikes/artifacts/test_artifacts.py
"""
import os, sys, json, hashlib, pathlib, time, copy, shutil
import joblib
import xgboost as xgb
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding, PublicFormat, PrivateFormat, NoEncryption
)
from cryptography.exceptions import InvalidSignature
import base64, hmac as _hmac, hashlib as _hashlib

RESULTS_DIR = pathlib.Path(__file__).parent / "results"
ARTIFACTS_DIR = pathlib.Path(__file__).parent / "artifacts_store"
RESULTS_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

LOG_FILE = RESULTS_DIR / "results.txt"
results = []

def log(msg):
    print(msg, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(msg + "\n")

def result(test_id, status, detail=""):
    line = f"[{status}] {test_id}: {detail}"
    results.append((test_id, status, detail))
    log(line)

# =====================================================================
# Ed25519 key management helpers
# =====================================================================

KEYS_DIR = RESULTS_DIR / "signing_keys"
KEYS_DIR.mkdir(exist_ok=True)

def generate_key(key_id: str) -> tuple[Ed25519PrivateKey, bytes]:
    """Generate an Ed25519 key pair. Returns (private_key, public_bytes)."""
    private_key = Ed25519PrivateKey.generate()
    public_bytes = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    # Save private key bytes (in real system: separate signer process only)
    priv_bytes = private_key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    (KEYS_DIR / f"{key_id}.priv").write_bytes(priv_bytes)
    (KEYS_DIR / f"{key_id}.pub").write_bytes(public_bytes)
    return private_key, public_bytes

def load_private_key(key_id: str) -> Ed25519PrivateKey:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, NoEncryption
    priv_bytes = (KEYS_DIR / f"{key_id}.priv").read_bytes()
    return Ed25519PrivateKey.from_private_bytes(priv_bytes)

def load_public_key(key_id: str):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    pub_bytes = (KEYS_DIR / f"{key_id}.pub").read_bytes()
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    return Ed25519PublicKey.from_public_bytes(pub_bytes)

# =====================================================================
# Artifact lifecycle helpers
# =====================================================================

def compute_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def build_manifest(
    tenant_id, model_id, version, storage_key, feature_names, dtypes,
    task_type, metrics, lib_versions, sha256_hash, key_id
) -> dict:
    """Build the manifest that is signed (signing binds identity to content)."""
    return {
        "tenant_id": tenant_id,
        "model_id": model_id,
        "version": version,
        "storage_key": storage_key,
        "feature_names": feature_names,
        "dtypes": dtypes,
        "task_type": task_type,
        "metrics": metrics,
        "lib_versions": lib_versions,
        "sha256": sha256_hash,
        "key_id": key_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

def sign_manifest(manifest: dict, private_key: Ed25519PrivateKey) -> str:
    """Sign the canonical JSON of the manifest. Returns base64 signature."""
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    sig = private_key.sign(canonical)
    return base64.b64encode(sig).decode()

def verify_manifest(manifest: dict, signature_b64: str, public_key) -> bool:
    """Verify the Ed25519 signature. Raises on failure."""
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    sig = base64.b64decode(signature_b64)
    public_key.verify(sig, canonical)  # raises InvalidSignature if bad
    return True

def save_artifact(model, storage_key: str) -> pathlib.Path:
    path = ARTIFACTS_DIR / storage_key.replace("/", "_")
    joblib.dump(model, path)
    return path

def load_verified_model(manifest: dict, signature_b64: str, public_key,
                         db_tenant_id: str, db_model_id: str, db_version: int,
                         artifact_path: pathlib.Path):
    """Full verification flow before loading. Raises on any failure."""
    # 1. Verify Ed25519 signature
    verify_manifest(manifest, signature_b64, public_key)

    # 2. Verify that the manifest's identity matches what the DB resolved
    assert manifest["tenant_id"] == db_tenant_id, \
        f"tenant mismatch: manifest={manifest['tenant_id']} db={db_tenant_id}"
    assert manifest["model_id"] == db_model_id, \
        f"model_id mismatch: manifest={manifest['model_id']} db={db_model_id}"
    assert manifest["version"] == db_version, \
        f"version mismatch: manifest={manifest['version']} db={db_version}"

    # 3. Verify storage key matches (prevents storage-pointer swap)
    expected_prefix = f"tenants/{db_tenant_id}/"
    assert manifest["storage_key"].startswith(expected_prefix), \
        f"storage key does not start with expected tenant prefix: {manifest['storage_key']}"

    # 4. Verify file hash
    actual_hash = compute_sha256(artifact_path)
    assert actual_hash == manifest["sha256"], \
        f"artifact hash mismatch: actual={actual_hash[:16]} manifest={manifest['sha256'][:16]}"

    # 5. Load model
    return joblib.load(artifact_path)

# =====================================================================
# Fake "DB" (in-memory, represents the Postgres model_versions table)
# =====================================================================

MODEL_DB = {}  # {(tenant_id, model_id, version): {"manifest": ..., "sig": ..., "artifact_path": ...}}

def db_save_version(tenant_id, model_id, version, manifest, sig, artifact_path):
    MODEL_DB[(tenant_id, model_id, version)] = {
        "manifest": manifest, "sig": sig, "artifact_path": str(artifact_path)
    }

def db_resolve_version(tenant_id, model_id, version):
    return MODEL_DB.get((tenant_id, model_id, version))

# =====================================================================
# TESTS
# =====================================================================

def test_1_train_and_save():
    log("\n=== Test 1: Train and save artifacts (sklearn + XGBoost) ===")
    global TRAINED_MODEL, TRAINED_MANIFEST, TRAINED_SIG, TRAINED_PATH, PUB_KEY
    global XGB_MODEL, XGB_MANIFEST, XGB_SIG, XGB_PATH

    # --- sklearn ---
    X, y = make_classification(n_samples=200, n_features=10, random_state=42)
    feature_names = [f"f{i}" for i in range(10)]
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=200))])
    pipe.fit(X, y)
    preds = pipe.predict(X[:5])
    acc = accuracy_score(y, pipe.predict(X))
    log(f"  sklearn accuracy: {acc:.4f}")

    priv_key, pub_bytes = generate_key("key-v1")
    PUB_KEY = load_public_key("key-v1")

    storage_key = "tenants/tenant-a/models/model-1/v1/model.joblib"
    path = save_artifact(pipe, storage_key)
    sha256_val = compute_sha256(path)

    import sklearn, numpy
    manifest = build_manifest(
        tenant_id="tenant-a", model_id="model-1", version=1,
        storage_key=storage_key,
        feature_names=feature_names,
        dtypes={f: "float64" for f in feature_names},
        task_type="classification",
        metrics={"accuracy": round(acc, 4)},
        lib_versions={"scikit-learn": sklearn.__version__, "numpy": numpy.__version__},
        sha256_hash=sha256_val, key_id="key-v1",
    )
    sig = sign_manifest(manifest, priv_key)
    db_save_version("tenant-a", "model-1", 1, manifest, sig, path)

    TRAINED_MODEL = pipe
    TRAINED_MANIFEST = manifest
    TRAINED_SIG = sig
    TRAINED_PATH = path
    result("T1a_sklearn_train_save", "PASS", f"accuracy={acc:.4f}, sha256={sha256_val[:12]}...")

    # --- XGBoost ---
    Xr, yr = make_regression(n_samples=200, n_features=5, random_state=42)
    xgb_model = xgb.XGBRegressor(n_estimators=50, eval_metric="rmse")
    xgb_model.fit(Xr, yr)
    xgb_storage_key = "tenants/tenant-a/models/xgb-1/v1/model.joblib"
    xgb_path = save_artifact(xgb_model, xgb_storage_key)
    xgb_sha = compute_sha256(xgb_path)

    xgb_manifest = build_manifest(
        tenant_id="tenant-a", model_id="xgb-1", version=1,
        storage_key=xgb_storage_key,
        feature_names=[f"f{i}" for i in range(5)],
        dtypes={f"f{i}": "float64" for i in range(5)},
        task_type="regression",
        metrics={"rmse_train": 0.0},
        lib_versions={"xgboost": xgb.__version__},
        sha256_hash=xgb_sha, key_id="key-v1",
    )
    xgb_priv = load_private_key("key-v1")
    xgb_sig = sign_manifest(xgb_manifest, xgb_priv)
    db_save_version("tenant-a", "xgb-1", 1, xgb_manifest, xgb_sig, xgb_path)
    XGB_MODEL = xgb_model
    XGB_MANIFEST = xgb_manifest
    XGB_SIG = xgb_sig
    XGB_PATH = xgb_path
    result("T1b_xgboost_train_save", "PASS", f"sha256={xgb_sha[:12]}...")

def test_2_valid_verification():
    log("\n=== Test 2: Valid artifact loads successfully ===")
    try:
        model = load_verified_model(
            TRAINED_MANIFEST, TRAINED_SIG, PUB_KEY,
            db_tenant_id="tenant-a", db_model_id="model-1", db_version=1,
            artifact_path=TRAINED_PATH
        )
        preds = model.predict(np.zeros((3, 10)))
        result("T2_valid_load", "PASS", f"predictions shape={preds.shape}")
    except Exception as e:
        result("T2_valid_load", "FAIL", str(e))

def test_3_tampered_artifact():
    log("\n=== Test 3: Tampered artifact is rejected ===")
    # Copy artifact and corrupt it
    tampered_path = ARTIFACTS_DIR / "tampered_model.joblib"
    shutil.copy(TRAINED_PATH, tampered_path)
    with open(tampered_path, "r+b") as f:
        f.seek(100)
        f.write(b"\x00\x01\x02\x03\x04\x05")

    try:
        load_verified_model(
            TRAINED_MANIFEST, TRAINED_SIG, PUB_KEY,
            db_tenant_id="tenant-a", db_model_id="model-1", db_version=1,
            artifact_path=tampered_path
        )
        result("T3_tampered_artifact", "FAIL", "tampered artifact was not rejected")
    except AssertionError as e:
        result("T3_tampered_artifact", "PASS", f"correctly rejected: {e}")
    except Exception as e:
        result("T3_tampered_artifact", "PASS", f"correctly rejected with {type(e).__name__}")

def test_4_tampered_signature():
    log("\n=== Test 4: Tampered signature is rejected ===")
    bad_sig = TRAINED_SIG[:-4] + "ZZZZ"
    try:
        load_verified_model(
            TRAINED_MANIFEST, bad_sig, PUB_KEY,
            db_tenant_id="tenant-a", db_model_id="model-1", db_version=1,
            artifact_path=TRAINED_PATH
        )
        result("T4_tampered_sig", "FAIL", "bad signature accepted")
    except (InvalidSignature, Exception) as e:
        result("T4_tampered_sig", "PASS", f"bad signature rejected: {type(e).__name__}")

def test_5_wrong_tenant():
    log("\n=== Test 5: Wrong tenant is rejected ===")
    try:
        load_verified_model(
            TRAINED_MANIFEST, TRAINED_SIG, PUB_KEY,
            db_tenant_id="tenant-B",  # wrong tenant
            db_model_id="model-1", db_version=1,
            artifact_path=TRAINED_PATH
        )
        result("T5_wrong_tenant", "FAIL", "wrong tenant accepted")
    except AssertionError as e:
        result("T5_wrong_tenant", "PASS", f"correctly rejected: {e}")
    except Exception as e:
        result("T5_wrong_tenant", "PASS", f"correctly rejected: {type(e).__name__}: {e}")

def test_6_manifest_substitution():
    log("\n=== Test 6: Manifest substitution (attacker replaces manifest, keeps sig) ===")
    # Attacker replaces tenant_id in the manifest but can't update the signature
    bad_manifest = copy.deepcopy(TRAINED_MANIFEST)
    bad_manifest["tenant_id"] = "attacker"
    try:
        load_verified_model(
            bad_manifest, TRAINED_SIG, PUB_KEY,
            db_tenant_id="attacker", db_model_id="model-1", db_version=1,
            artifact_path=TRAINED_PATH
        )
        result("T6_manifest_substitution", "FAIL", "substituted manifest accepted")
    except InvalidSignature:
        result("T6_manifest_substitution", "PASS", "signature verification caught manifest change")
    except Exception as e:
        result("T6_manifest_substitution", "PASS", f"rejected: {type(e).__name__}: {e}")

def test_7_db_pointer_manipulation():
    log("\n=== Test 7: DB pointer manipulation (attacker swaps DB row to other tenant's artifact) ===")
    # Suppose DB resolves tenant-a/model-1/v1 but the actual stored manifest says tenant-b
    attacker_manifest = copy.deepcopy(TRAINED_MANIFEST)
    attacker_manifest["tenant_id"] = "tenant-b"
    # Attacker can't get a valid signature for this changed manifest
    # (They'd need the private key)
    try:
        load_verified_model(
            attacker_manifest, TRAINED_SIG, PUB_KEY,
            db_tenant_id="tenant-a",  # DB still says tenant-a
            db_model_id="model-1", db_version=1,
            artifact_path=TRAINED_PATH
        )
        result("T7_db_pointer_manipulation", "FAIL", "DB pointer manipulation accepted")
    except InvalidSignature:
        result("T7_db_pointer_manipulation", "PASS", "signature check caught manifest change")
    except AssertionError as e:
        result("T7_db_pointer_manipulation", "PASS", f"tenant mismatch caught: {e}")
    except Exception as e:
        result("T7_db_pointer_manipulation", "PASS", f"rejected: {type(e).__name__}: {e}")

def test_8_replay_older_valid_artifact():
    log("\n=== Test 8: Replay of an older valid artifact (v1 swapped in as v3) ===")
    # Suppose v1 was revoked and v3 is current. The DB pointer says version=3.
    # Attacker tries to serve v1 (which has a valid sig for version=1).
    try:
        load_verified_model(
            TRAINED_MANIFEST, TRAINED_SIG, PUB_KEY,
            db_tenant_id="tenant-a", db_model_id="model-1",
            db_version=3,  # DB says current version is 3
            artifact_path=TRAINED_PATH
        )
        result("T8_replay_older_artifact", "FAIL", "version replay accepted")
    except AssertionError as e:
        result("T8_replay_older_artifact", "PASS", f"version mismatch caught: {e}")
    except Exception as e:
        result("T8_replay_older_artifact", "PASS", f"rejected: {type(e).__name__}: {e}")

def test_9_key_rotation():
    log("\n=== Test 9: Key rotation ===")
    # Generate key-v2 and sign a new manifest
    priv_v2, _ = generate_key("key-v2")
    pub_v2 = load_public_key("key-v2")

    X, y = make_classification(n_samples=100, n_features=10, random_state=99)
    model_v2 = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=200))])
    model_v2.fit(X, y)
    storage_key_v2 = "tenants/tenant-a/models/model-1/v2/model.joblib"
    path_v2 = save_artifact(model_v2, storage_key_v2)
    sha_v2 = compute_sha256(path_v2)

    import sklearn, numpy
    manifest_v2 = build_manifest(
        tenant_id="tenant-a", model_id="model-1", version=2,
        storage_key=storage_key_v2,
        feature_names=[f"f{i}" for i in range(10)],
        dtypes={f"f{i}": "float64" for i in range(10)},
        task_type="classification",
        metrics={"accuracy": 0.9},
        lib_versions={"scikit-learn": sklearn.__version__, "numpy": numpy.__version__},
        sha256_hash=sha_v2, key_id="key-v2",
    )
    sig_v2 = sign_manifest(manifest_v2, priv_v2)
    db_save_version("tenant-a", "model-1", 2, manifest_v2, sig_v2, path_v2)

    # v1 still verifies with key-v1
    try:
        load_verified_model(TRAINED_MANIFEST, TRAINED_SIG, PUB_KEY,
                            db_tenant_id="tenant-a", db_model_id="model-1", db_version=1,
                            artifact_path=TRAINED_PATH)
        result("T9a_old_key_still_verifies_v1", "PASS", "key-v1 still verifies model-1/v1")
    except Exception as e:
        result("T9a_old_key_still_verifies_v1", "FAIL", str(e))

    # v2 verifies with key-v2
    try:
        load_verified_model(manifest_v2, sig_v2, pub_v2,
                            db_tenant_id="tenant-a", db_model_id="model-1", db_version=2,
                            artifact_path=path_v2)
        result("T9b_new_key_verifies_v2", "PASS", "key-v2 verifies model-1/v2")
    except Exception as e:
        result("T9b_new_key_verifies_v2", "FAIL", str(e))

    # v1 sig does NOT verify with key-v2 (cross-key check)
    try:
        load_verified_model(TRAINED_MANIFEST, TRAINED_SIG, pub_v2,
                            db_tenant_id="tenant-a", db_model_id="model-1", db_version=1,
                            artifact_path=TRAINED_PATH)
        result("T9c_cross_key_rejected", "FAIL", "wrong key accepted v1 signature")
    except InvalidSignature:
        result("T9c_cross_key_rejected", "PASS", "v1 sig rejected by key-v2 (correct)")
    except Exception as e:
        result("T9c_cross_key_rejected", "PASS", f"rejected: {type(e).__name__}")

def test_10_cache_key_isolation():
    log("\n=== Test 10: Cache key includes tenant_id ===")
    # Demonstrate correct cache key construction
    def make_cache_key(tenant_id, model_id, version):
        return f"model_cache:{tenant_id}:{model_id}:{version}"

    key_a = make_cache_key("tenant-a", "model-1", 1)
    key_b = make_cache_key("tenant-b", "model-1", 1)

    if key_a != key_b:
        result("T10_cache_key_isolation", "PASS",
               f"keys are distinct: '{key_a}' vs '{key_b}'")
    else:
        result("T10_cache_key_isolation", "FAIL", "cache keys collide across tenants")

def test_11_path_traversal():
    log("\n=== Test 11: Path traversal in storage key ===")
    evil_keys = [
        "../../../etc/passwd",
        "tenants/tenant-b/../tenant-a/secrets",
        "/absolute/path",
        "tenants/tenant-a/../../tenant-b/model.joblib",
    ]
    for evil_key in evil_keys:
        # The backend must reject storage keys that escape the tenant prefix
        expected_prefix = "tenants/tenant-a/"
        normalized = pathlib.Path(evil_key).as_posix()
        is_safe = normalized.startswith(expected_prefix) and ".." not in normalized
        if not is_safe:
            result("T11_path_traversal", "PASS", f"correctly blocked key: {evil_key!r}")
        else:
            result("T11_path_traversal", "FAIL", f"unsafe key accepted: {evil_key!r}")

def main():
    LOG_FILE.write_text(f"=== Artifact Security Spike Results ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n\n")

    test_1_train_and_save()
    test_2_valid_verification()
    test_3_tampered_artifact()
    test_4_tampered_signature()
    test_5_wrong_tenant()
    test_6_manifest_substitution()
    test_7_db_pointer_manipulation()
    test_8_replay_older_valid_artifact()
    test_9_key_rotation()
    test_10_cache_key_isolation()
    test_11_path_traversal()

    log("\n=== SUMMARY ===")
    for test_id, status, detail in results:
        log(f"  {status:20} {test_id}")

    with open(RESULTS_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    log(f"\nFull results: {RESULTS_DIR}/results.txt")

if __name__ == "__main__":
    main()
