"""Cross-tenant isolation across every endpoint.

Tenant "acme" owns a dataset, a finished model, a queued job, a user and an API key.
Tenant "globex" then tries to read, change or use each of them. Every attempt must look
exactly like asking for something that doesn't exist (404), and acme must not notice.

``test_every_route_is_covered`` fails when someone adds an endpoint without adding it to
this table, so new endpoints can't silently skip the isolation check.
"""

import io
import re

import psycopg
import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from studio.intent.repo import IntentRepo
from studio.monitoring import MonitoringRepo
from tests.conftest import Tenant, make_tenant
from tests.test_train import make_df


@pytest.fixture
def app(clean_db, storage_root):
    return create_app(storage_root, clean_db)


@pytest.fixture
def world(app, auth, worker, clean_db):
    """acme's resources, plus clients for both tenants."""
    acme, globex = make_tenant(auth, "acme"), make_tenant(auth, "globex")
    a, g = TestClient(app, headers=acme.h), TestClient(app, headers=globex.h)

    csv = make_df().to_csv(index=False).encode()
    ds = a.post("/datasets", files={"file": ("d.csv", io.BytesIO(csv), "text/csv")}).json()
    assert worker.run_once() is True  # the quality report queued by the upload
    done = a.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression"},
    ).json()
    assert worker.run_once() is True
    queued = a.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression"},
    ).json()
    member = a.post("/users", json={"email": "m@acme.example.com", "role": "member"}).json()
    key = a.post("/keys", json={"name": "ci"}).json()
    invite = a.post("/invites", json={"email": "new@acme.example.com", "role": "member"}).json()
    cred = a.post(
        "/llm/credentials", json={"provider": "anthropic", "api_key": "sk-acme-secret-0123456789"}
    ).json()
    intent = IntentRepo(clean_db).create(
        "acme", ds["dataset_id"], "predict spend", acme.owner.user_id
    )
    alert = {"kind": "drift", "key": "age", "severity": "critical", "message": "m", "details": {}}
    MonitoringRepo(clean_db).sync_alerts("acme", done["model_name"], done["model_id"], [alert])
    alert_id = MonitoringRepo(clean_db).alerts("acme", done["model_name"])[0]["id"]
    return {
        "alert_id": alert_id,
        "a": a,
        "g": g,
        "acme": acme,
        "globex": globex,
        "ds": ds["dataset_id"],
        "model": done["model_id"],
        "job": done["job_id"],
        "queued_job": queued["job_id"],
        "member": member["user_id"],
        "key": key["key_id"],
        "invite": invite["invite_id"],
        "cred": cred["credential_id"],
        "intent_id": intent["id"],
        "name": done["model_name"],
        "version": 1,
        "feature": "intent",
    }


# (method, path template, json body). Each is a request *from globex* naming acme's resources.
ATTACKS = [
    ("GET", "/datasets/{ds}", None),
    ("GET", "/datasets/{ds}/report", None),
    ("GET", "/datasets/{ds}/report?target=spend&task=regression", None),
    ("POST", "/datasets/{ds}/taskspec/validate", {"task": "regression", "target": "spend"}),
    ("POST", "/datasets/{ds}/analyze", {}),
    ("POST", "/datasets/{ds}/analyze", {"target": "spend", "task": "regression"}),
    (
        "POST",
        "/models/train",
        {"dataset_id": "{ds}", "target": "spend", "task": "regression"},
    ),
    (
        "POST",
        "/models/train",
        {"dataset_id": "{ds}", "task_spec": {"task": "regression", "target": "spend"}},
    ),
    ("POST", "/datasets/{ds}/intents", {"text": "predict spend"}),
    ("GET", "/intents/{intent_id}", None),
    ("POST", "/intents/{intent_id}/answers", {"answers": [{"answer": "yes"}]}),
    ("POST", "/intents/{intent_id}/retry", None),
    ("POST", "/intents/{intent_id}/confirm", None),
    ("POST", "/intents/{intent_id}/cancel", None),
    ("GET", "/datasets/{ds}/lineage", None),
    ("GET", "/models/{name}/versions", None),
    ("GET", "/models/{name}/versions/{version}", None),
    ("GET", "/models/{name}/history", None),
    ("POST", "/models/{name}/versions/{version}/promote", {}),
    ("POST", "/models/{name}/rollback", {}),
    ("GET", "/models/{name}/retrain-check", None),
    ("POST", "/models/{name}/retrain", {}),
    ("GET", "/jobs/{job}", None),
    ("GET", "/jobs/{queued_job}", None),
    ("POST", "/jobs/{queued_job}/cancel", None),
    ("POST", "/jobs/{job}/cancel", None),
    ("GET", "/models/{model}", None),
    ("GET", "/models/{model}/experiment", None),
    ("POST", "/models/{model}/predict", {"rows": [{"age": 40, "city": "a"}]}),
    ("POST", "/models/{name}/predict", {"rows": [{"age": 40, "city": "a"}]}),
    ("GET", "/models/{model}/card", None),
    ("GET", "/models/{name}/card", None),
    ("POST", "/models/{model}/actuals", {"actuals": [{"prediction_id": 1, "actual": 1.0}]}),
    ("POST", "/models/{name}/actuals", {"actuals": [{"prediction_id": 1, "actual": 1.0}]}),
    ("GET", "/models/{name}/monitoring", None),
    ("POST", "/models/{name}/monitor", None),
    ("GET", "/models/{name}/alerts", None),
    ("POST", "/models/{name}/alerts/{alert_id}/acknowledge", None),
    ("DELETE", "/users/{member}", None),
    ("DELETE", "/keys/{key}", None),
    ("DELETE", "/invites/{invite}", None),
    ("PUT", "/llm/credentials/{cred}", {"api_key": "sk-globex-attempt-0123456789"}),
    ("DELETE", "/llm/credentials/{cred}", None),
    ("GET", "/llm/credentials/{cred}/models", None),
    ("POST", "/llm/credentials/{cred}/test", {"model": "m"}),
    ("PUT", "/llm/active/{feature}", {"credential_id": "{cred}", "model": "m"}),
    (
        "PUT",
        "/llm/active/{feature}",
        {
            "credential_id": "{cred}",
            "model": "m",
            "fallbacks": [{"credential_id": "{cred}", "model": "n"}],
        },
    ),
]

# Endpoints that take no resource id: they are scoped by the key alone. Each is checked
# below to return only the caller's own data.
OWN_SCOPE = {
    ("GET", "/health"),
    ("GET", "/me"),
    # sign-in: public, or about the caller's own session
    ("POST", "/auth/login"),
    ("POST", "/auth/logout"),
    ("POST", "/auth/password"),
    ("POST", "/auth/invites/accept"),
    ("GET", "/auth/invites/{token}"),
    ("GET", "/invites"),
    ("POST", "/invites"),
    ("GET", "/audit"),
    ("GET", "/users"),
    ("POST", "/users"),
    ("GET", "/keys"),
    ("POST", "/keys"),
    ("POST", "/datasets"),
    ("GET", "/datasets"),
    ("GET", "/models"),
    ("GET", "/alerts"),
    ("GET", "/llm/providers"),
    ("GET", "/llm/credentials"),
    ("POST", "/llm/credentials"),
    ("GET", "/llm/active"),
    ("DELETE", "/llm/active/{feature}"),
    ("GET", "/llm/audit"),
}


# Endpoints that take a file upload, so they are exercised by their own test below.
UPLOADS = {("POST", "/datasets/{ds}/append")}


def fill(value, world):
    if isinstance(value, str):
        return value.format(**world) if "{" in value else value
    if isinstance(value, dict):
        return {k: fill(v, world) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, world) for v in value]
    return value


def shape(path: str) -> str:
    """A path with its parameter names erased: /jobs/{job_id} and /jobs/{job} match."""
    return re.sub(r"\{[^}]*\}", "{}", path.split("?")[0])


def test_every_route_is_covered(app):
    routes = set()
    for route in app.routes:
        path = getattr(route, "path", "")
        if path in ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"):
            continue
        if path.startswith("/platform"):  # the owner console has its own separation tests
            continue
        routes |= {(m, shape(path)) for m in route.methods - {"HEAD", "OPTIONS"}}
    covered = (
        {(m, shape(p)) for m, p, _ in ATTACKS}
        | {(m, shape(p)) for m, p in OWN_SCOPE}
        | {(m, shape(p)) for m, p in UPLOADS}
    )
    assert routes - covered == set(), "add these endpoints to the isolation tests"
    assert covered - routes == set(), "stale entries in the isolation tests"


@pytest.mark.parametrize(("method", "path", "body"), ATTACKS, ids=lambda v: str(v)[:40])
def test_another_tenant_gets_404_for_every_resource(world, method, path, body):
    r = world["g"].request(
        method, fill(path, world), **({"json": fill(body, world)} if body is not None else {})
    )
    assert r.status_code == 404, (method, path, r.status_code, r.text)


GHOSTS = [
    ("GET", "/datasets/{ds}"),
    ("GET", "/datasets/{ds}/report"),
    ("POST", "/datasets/{ds}/analyze"),
    ("GET", "/intents/{intent_id}"),
    ("GET", "/models/{name}/versions"),
    ("GET", "/models/{name}/history"),
    ("GET", "/models/{name}/monitoring"),
    ("GET", "/models/{name}/alerts"),
    ("POST", "/models/{name}/alerts/{alert_id}/acknowledge"),
    ("GET", "/jobs/{job}"),
    ("POST", "/jobs/{queued_job}/cancel"),
    ("GET", "/models/{model}"),
    ("DELETE", "/users/{member}"),
    ("DELETE", "/keys/{key}"),
    ("DELETE", "/llm/credentials/{cred}"),
    ("GET", "/llm/credentials/{cred}/models"),
]


@pytest.mark.parametrize(("method", "path"), GHOSTS)
def test_another_tenants_resource_looks_exactly_like_a_missing_one(world, method, path):
    """Same status and same body, so a response never confirms that an id exists."""
    nothing = {
        "ds": "0" * 32,
        "model": "0" * 32,
        "member": "0" * 32,
        "key": "0" * 32,
        "cred": "0" * 32,
        "intent_id": "0" * 32,
        "name": "no-such-model",
        "alert_id": 999999,
        "feature": "intent",
        "job": 999999,
        "queued_job": 999999,
    }
    real = world["g"].request(method, fill(path, world))
    ghost = world["g"].request(method, fill(path, nothing))
    assert (real.status_code, real.json()) == (ghost.status_code, ghost.json())


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("PUT", "/llm/credentials/{cred}", {"api_key": "sk-globex-attempt-0123456789"}),
        ("POST", "/llm/credentials/{cred}/test", {"model": "m"}),
        ("PUT", "/llm/active/{feature}", {"credential_id": "{cred}", "model": "m"}),
    ],
)
def test_another_tenants_credential_looks_exactly_like_a_missing_one(world, method, path, body):
    nothing = {"cred": "0" * 32, "feature": "intent"}
    real = world["g"].request(method, fill(path, world), json=fill(body, world))
    ghost = world["g"].request(method, fill(path, nothing), json=fill(body, nothing))
    assert (
        (real.status_code, real.json()) == (ghost.status_code, ghost.json()) == (404, real.json())
    )


def test_acme_is_unaffected_by_globexs_attempts(world):
    g, a = world["g"], world["a"]
    for method, path, body in ATTACKS:
        kw = {"json": fill(body, world)} if body is not None else {}
        g.request(method, fill(path, world), **kw)

    assert a.get(f"/jobs/{world['queued_job']}").json()["status"] == "todo"  # not cancelled
    assert a.get(f"/models/{world['model']}").status_code == 200
    assert a.get(f"/datasets/{world['ds']}").status_code == 200
    assert world["member"] in {u["user_id"] for u in a.get("/users").json() if not u["disabled"]}
    still = {k["key_id"]: k["revoked"] for k in a.get("/keys").json()}
    assert still[world["key"]] is False  # globex could not revoke acme's key
    assert a.get("/me").status_code == 200
    assert a.get(f"/intents/{world['intent_id']}").json()["status"] == "interpreting"
    assert [v["status"] for v in a.get(f"/models/{world['name']}/versions").json()["versions"]] == [
        "production"
    ]
    creds = a.get("/llm/credentials").json()
    assert [c["credential_id"] for c in creds] == [world["cred"]]  # not rotated or removed
    assert creds[0]["key_hint"] == "6789"


def test_listings_only_ever_show_the_callers_own_data(world):
    g = world["g"]
    assert [u["email"] for u in g.get("/users").json()] == ["owner@globex.example.com"]
    assert {k["email"] for k in g.get("/keys").json()} == {"owner@globex.example.com"}
    assert g.get("/me").json()["tenant"] == "globex"
    # a new dataset lands under globex's own prefix and is invisible to acme
    csv = make_df().to_csv(index=False).encode()
    mine = g.post("/datasets", files={"file": ("d.csv", io.BytesIO(csv), "text/csv")}).json()
    assert world["a"].get(f"/datasets/{mine['dataset_id']}").status_code == 404
    assert g.get("/llm/credentials").json() == [] and g.get("/llm/audit").json() == []
    assert g.get("/invites").json() == []
    assert [d["dataset_id"] for d in g.get("/datasets").json()["datasets"]] == [mine["dataset_id"]]
    assert world["ds"] in [d["dataset_id"] for d in world["a"].get("/datasets").json()["datasets"]]
    assert {e["action"] for e in g.get("/audit").json()} <= {"login", "invite.created"}
    assert all("acme" not in repr(e) for e in g.get("/audit").json())
    assert g.get("/llm/active").json() == {"intent": None}


def test_a_removed_users_key_is_useless_even_with_a_valid_id(world):
    a = world["a"]
    r = a.post("/users", json={"email": "gone@acme.example.com", "role": "member"}).json()
    c = TestClient(a.app, headers=Tenant.headers(r["api_key"]))
    assert c.get("/me").status_code == 200
    a.delete(f"/users/{r['user_id']}")
    assert c.get("/me").status_code == 401


def test_member_cannot_reach_admin_endpoints_in_their_own_tenant(world):
    a = world["a"]
    r = a.post("/users", json={"email": "low@acme.example.com", "role": "member"}).json()
    member = TestClient(a.app, headers=Tenant.headers(r["api_key"]))
    assert member.get("/users").status_code == 403
    assert member.post("/users", json={"email": "x@acme.example.com"}).status_code == 403
    assert member.delete(f"/users/{world['member']}").status_code == 403
    # ...but can do ordinary work with the tenant's data
    assert member.get(f"/datasets/{world['ds']}").status_code == 200
    assert member.get(f"/models/{world['model']}").status_code == 200
    # and can't revoke someone else's key (indistinguishable from a missing key)
    assert member.delete(f"/keys/{world['key']}").status_code == 404


def test_storage_keys_of_both_tenants_stay_in_their_own_prefix(world, store):
    for key in store.backend.list_keys("tenants/acme"):
        assert key.startswith("tenants/acme/")
    assert store.backend.list_keys("tenants/globex") == []
    row = store.registry.get(f"tenants/acme/datasets/{world['ds']}/data.parquet")
    assert row is not None


def test_another_tenant_cannot_append_to_a_dataset(world):
    csv = make_df().to_csv(index=False).encode()
    files = {"file": ("more.csv", io.BytesIO(csv), "text/csv")}
    r = world["g"].post(f"/datasets/{world['ds']}/append", files=files)
    assert r.status_code == 404
    ghost = world["g"].post(
        f"/datasets/{'0' * 32}/append", files={"file": ("more.csv", io.BytesIO(csv), "text/csv")}
    )
    assert (r.status_code, r.json()) == (ghost.status_code, ghost.json())
    assert world["a"].get(f"/datasets/{world['ds']}").json()["rows"] == 200


def test_the_same_model_name_in_another_tenant_never_gets_acmes_champion(world, clean_db):
    """globex training a model called like acme's starts its own history: acme's production
    version is not its champion, so nothing of acme's is loaded or scored for globex."""
    g = world["g"]
    csv = make_df().to_csv(index=False).encode()
    ds = g.post("/datasets", files={"file": ("d.csv", io.BytesIO(csv), "text/csv")}).json()
    body = {"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression"}
    t = g.post("/models/train", json=body).json()
    assert t["model_name"] == world["name"]
    with psycopg.connect(clean_db) as conn:
        payload = conn.execute("SELECT payload FROM jobs WHERE id = %s", (t["job_id"],)).fetchone()
    assert "champion_model_id" not in payload[0]
    assert g.get("/models").json() == {"models": []}  # nothing finished for globex yet


def test_alerts_and_logged_predictions_stay_inside_their_tenant(world):
    """globex sees none of acme's alerts, and acme's alert is still open after globex's
    attempts to acknowledge it."""
    assert world["g"].get("/alerts").json() == {"alerts": []}
    live = world["a"].get("/alerts").json()["alerts"]
    assert [x["alert_id"] for x in live] == [world["alert_id"]] and live[0]["status"] == "open"
    gone = world["g"].post(f"/models/{world['name']}/alerts/{world['alert_id']}/acknowledge")
    assert gone.status_code == 404
    assert world["a"].get("/alerts").json()["alerts"][0]["status"] == "open"
