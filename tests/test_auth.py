"""Authentication, roles and API-key lifecycle."""

import psycopg
import pytest
from fastapi.testclient import TestClient

from studio import auth as auth_mod
from studio.api.main import create_app
from studio.auth import AuthError, AuthRepo, Forbidden
from tests.conftest import Tenant, make_tenant

# ---- keys ------------------------------------------------------------------------


def test_generated_keys_are_unique_well_formed_and_only_their_hash_is_stored():
    a, b = auth_mod.generate_key(), auth_mod.generate_key()
    assert a[1] != b[1]
    key_id, plaintext, digest = a
    assert auth_mod.parse_key(plaintext)[0] == key_id
    assert len(digest) == 64 and digest not in plaintext
    secret = auth_mod.parse_key(plaintext)[1]
    assert secret not in digest and len(secret) == 43  # 256 bits of randomness


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "studio_",
        "nope",
        "studio_" + "0" * 32 + "_short",
        "studio_" + "0" * 32 + "_" + "a" * 43 + "\n",  # fullmatch, not match
        "studio_" + "G" * 32 + "_" + "a" * 43,
        "Bearer studio_" + "0" * 32 + "_" + "a" * 43,
    ],
)
def test_malformed_keys_never_authenticate(auth: AuthRepo, bad):
    assert auth_mod.parse_key(bad) is None
    assert auth.authenticate(bad) is None


def test_the_database_holds_a_hash_never_the_key(auth: AuthRepo, clean_db):
    t = make_tenant(auth, "acme")
    secret = auth_mod.parse_key(t.owner_key)[1]
    with psycopg.connect(clean_db) as conn:
        rows = conn.execute("SELECT * FROM api_keys").fetchall()
        dump = repr(rows) + repr(conn.execute("SELECT * FROM users").fetchall())
    assert secret not in dump and t.owner_key not in dump


def test_valid_key_authenticates_to_its_own_tenant_and_user(auth: AuthRepo):
    acme, globex = make_tenant(auth, "acme"), make_tenant(auth, "globex")
    p = auth.authenticate(acme.owner_key)
    assert (p.tenant_id, p.role, p.email) == ("acme", "owner", "owner@acme.example.com")
    assert auth.authenticate(globex.owner_key).tenant_id == "globex"


def test_wrong_secret_for_a_real_key_id_is_rejected(auth: AuthRepo):
    t = make_tenant(auth, "acme")
    key_id = auth_mod.parse_key(t.owner_key)[0]
    forged = f"studio_{key_id}_{'x' * 43}"
    assert auth.authenticate(forged) is None


def test_revoked_expired_and_disabled_keys_stop_working(auth: AuthRepo, clean_db):
    t = make_tenant(auth, "acme")
    owner = t.owner

    revoked = auth.create_key(owner, "temp", None)
    assert auth.authenticate(revoked.plaintext)
    assert auth.revoke_key(owner, revoked.key_id) is True
    assert auth.authenticate(revoked.plaintext) is None
    assert auth.revoke_key(owner, revoked.key_id) is False  # already revoked

    expiring = auth.create_key(owner, "short", 1)
    with psycopg.connect(clean_db, autocommit=True) as conn:
        conn.execute("UPDATE api_keys SET expires_at = now() - interval '1 second'")
    assert auth.authenticate(expiring.plaintext) is None

    user, key = auth.create_user(owner, "dev@acme.example.com", "member")
    assert auth.authenticate(key.plaintext)
    assert auth.disable_user(owner, user["id"]) is True
    assert auth.authenticate(key.plaintext) is None  # disabling a user kills their keys


def test_last_used_is_recorded_but_not_written_on_every_request(auth: AuthRepo, clean_db):
    t = make_tenant(auth, "acme")

    def last_used():
        with psycopg.connect(clean_db) as conn:
            return conn.execute("SELECT last_used_at FROM api_keys").fetchone()[0]

    with psycopg.connect(clean_db, autocommit=True) as conn:
        conn.execute("UPDATE api_keys SET last_used_at = NULL")  # make_tenant used the key once
    assert last_used() is None
    auth.authenticate(t.owner_key)
    first = last_used()
    assert first is not None
    auth.authenticate(t.owner_key)
    assert last_used() == first  # within the resolution window: no extra write


# ---- tenant and user creation ---------------------------------------------------


@pytest.mark.parametrize("bad", ["", "Acme", "a_b", "-a", "a-", "a" * 64, "a b", "../x", "a/b"])
def test_tenant_ids_are_restricted(auth: AuthRepo, bad):
    with pytest.raises(AuthError):
        auth.create_tenant(bad, "x", "o@example.com", None, None)


def test_duplicate_tenant_and_duplicate_email_are_refused(auth: AuthRepo):
    t = make_tenant(auth, "acme")
    with pytest.raises(AuthError, match="already exists"):
        auth.create_tenant("acme", "x", "o2@example.com", None, None)
    with pytest.raises(AuthError, match="already exists"):
        auth.create_user(t.owner, "OWNER@acme.example.com", "member")  # case-insensitive
    # sign-in is by email, so one address is one user across all workspaces
    other = make_tenant(auth, "globex")
    with pytest.raises(AuthError, match="already exists"):
        auth.create_user(other.owner, "owner@acme.example.com", "member")


def test_a_failed_tenant_creation_leaves_nothing_behind(auth: AuthRepo, clean_db):
    with pytest.raises(AuthError):
        auth.create_tenant("newco", "x", "not-an-email", None, None)
    with psycopg.connect(clean_db) as conn:
        assert conn.execute("SELECT count(*) FROM tenants WHERE id = 'newco'").fetchone()[0] == 0


@pytest.mark.parametrize("bad", ["", "a", "a b@c.d", "a@b", "@x.com", "a@@b.com", "x" * 300])
def test_emails_are_validated(auth: AuthRepo, bad):
    t = make_tenant(auth, "acme")
    with pytest.raises(AuthError):
        auth.create_user(t.owner, bad, "member")


# ---- roles ------------------------------------------------------------------------


def principal(auth: AuthRepo, owner: Tenant, role: str, email: str):
    _, key = auth.create_user(owner.owner, email, role)
    return auth.authenticate(key.plaintext), key.plaintext


def test_members_cannot_manage_users_but_admins_can(auth: AuthRepo):
    t = make_tenant(auth, "acme")
    member, _ = principal(auth, t, "member", "m@acme.example.com")
    admin, _ = principal(auth, t, "admin", "a@acme.example.com")
    with pytest.raises(Forbidden):
        auth.create_user(member, "x@acme.example.com", "member")
    with pytest.raises(Forbidden):
        auth.disable_user(member, admin.user_id)
    user, _ = auth.create_user(admin, "x@acme.example.com", "member")
    assert auth.disable_user(admin, user["id"]) is True


def test_nobody_can_grant_or_remove_a_role_above_their_own(auth: AuthRepo):
    t = make_tenant(auth, "acme")
    admin, _ = principal(auth, t, "admin", "a@acme.example.com")
    with pytest.raises(Forbidden):
        auth.create_user(admin, "boss@acme.example.com", "owner")  # no self-service promotion
    with pytest.raises(Forbidden):
        auth.disable_user(admin, t.owner.user_id)  # an admin can't remove the owner
    with pytest.raises(AuthError, match="yourself"):
        auth.disable_user(t.owner, t.owner.user_id)


def test_key_visibility_and_revocation_follow_roles(auth: AuthRepo):
    t = make_tenant(auth, "acme")
    m1, _ = principal(auth, t, "member", "m1@acme.example.com")
    m2, _ = principal(auth, t, "member", "m2@acme.example.com")
    admin, _ = principal(auth, t, "admin", "a@acme.example.com")

    assert {k["email"] for k in auth.list_keys(m1)} == {"m1@acme.example.com"}
    assert {k["email"] for k in auth.list_keys(admin)} >= {
        "m1@acme.example.com",
        "m2@acme.example.com",
    }
    assert all("secret" not in k and "secret_sha256" not in k for k in auth.list_keys(admin))

    m2_key = auth.list_keys(m2)[0]["id"]
    assert auth.revoke_key(m1, m2_key) is False  # a member can't touch others' keys
    owner_key = auth.list_keys(t.owner)[0]["id"]
    with pytest.raises(Forbidden):
        auth.revoke_key(admin, owner_key)  # an admin can't revoke the owner's key
    assert auth.revoke_key(admin, m2_key) is True


def test_database_refuses_a_key_for_a_user_of_another_tenant(auth: AuthRepo, clean_db):
    a, b = make_tenant(auth, "acme"), make_tenant(auth, "globex")
    from studio.storage.keys import new_id

    with (
        psycopg.connect(clean_db, autocommit=True) as conn,
        pytest.raises(psycopg.errors.ForeignKeyViolation),
    ):
        conn.execute(
            "INSERT INTO api_keys (id, tenant_id, user_id, name, secret_sha256) "
            "VALUES (%s, 'acme', %s, 'x', %s)",
            (new_id(), b.owner.user_id, "0" * 64),
        )
    assert a.owner.tenant_id == "acme"


# ---- HTTP layer -----------------------------------------------------------------------


@pytest.fixture
def app(clean_db, storage_root):
    return create_app(storage_root, clean_db)


PUBLIC_SIGN_IN = {
    "/auth/login",
    "/auth/invites/accept",
    "/auth/invites/{token}",
    "/platform/auth/login",
    "/platform/auth/setup/start",
    "/platform/auth/setup/confirm",
}


def test_health_and_the_sign_in_routes_are_the_only_open_endpoints(app):
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    open_routes = []
    for route in app.routes:
        path = getattr(route, "path", "")
        if path in ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc", "/health"):
            continue
        if path in PUBLIC_SIGN_IN:  # the only other open routes: they are how you get in
            continue
        for method in route.methods - {"HEAD", "OPTIONS"}:
            url = path.replace("{job_id}", "1").replace("{", "").replace("}", "")
            kwargs = {"json": {}} if method in ("POST", "PUT", "PATCH") else {}
            r = c.request(method, url, **kwargs)
            if r.status_code != 401:
                open_routes.append((method, path, r.status_code))
    assert open_routes == []


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer nope"},
        {"Authorization": "Basic Zm9vOmJhcg=="},
        {"Authorization": "studio_" + "0" * 32 + "_" + "a" * 43},  # no scheme
        {"X-API-Key": "studio_" + "0" * 32 + "_" + "a" * 43},
    ],
)
def test_requests_without_valid_credentials_get_the_same_401(app, headers):
    r = TestClient(app).get("/me", headers=headers)
    assert r.status_code == 401
    assert r.json() == {"detail": "missing or invalid credentials"}
    assert r.headers["www-authenticate"] == "Bearer"


def test_a_tenant_header_or_query_cannot_override_the_key(app, auth):
    a, b = make_tenant(auth, "acme"), make_tenant(auth, "globex")
    c = TestClient(app, headers={**a.h, "X-Tenant": "globex", "X-Tenant-Id": "globex"})
    assert (
        c.get("/me", params={"tenant": "globex", "tenant_id": "globex"}).json()["tenant"] == "acme"
    )
    assert b.id == "globex"


def test_me_endpoint(app, auth):
    t = make_tenant(auth, "acme")
    r = TestClient(app, headers=t.h).get("/me")
    assert r.json() == {
        "tenant": "acme",
        "user_id": t.owner.user_id,
        "email": "owner@acme.example.com",
        "role": "owner",
        "auth": "api_key",
        "suspended": False,
    }


def test_user_and_key_lifecycle_over_http(app, auth):
    t = make_tenant(auth, "acme")
    owner = TestClient(app, headers=t.h)

    r = owner.post("/users", json={"email": "ana@acme.example.com", "role": "member"})
    assert r.status_code == 201, r.text
    ana = r.json()
    ana_client = TestClient(app, headers=Tenant.headers(ana["api_key"]))
    assert ana_client.get("/me").json()["role"] == "member"

    # members: no user management, but may manage their own keys
    assert ana_client.get("/users").status_code == 403
    assert ana_client.post("/users", json={"email": "x@acme.example.com"}).status_code == 403
    new = ana_client.post("/keys", json={"name": "laptop", "expires_in_days": 30}).json()
    assert new["api_key"].startswith("studio_")
    listed = ana_client.get("/keys").json()
    assert {k["key_id"] for k in listed} == {ana["key_id"], new["key_id"]}
    assert all("api_key" not in k and "secret_sha256" not in k for k in listed)  # shown once

    assert ana_client.delete(f"/keys/{ana['key_id']}").json()["revoked"] is True
    assert ana_client.get("/me").status_code == 401  # revoked key stops working at once
    new_client = TestClient(app, headers=Tenant.headers(new["api_key"]))
    assert new_client.get("/me").status_code == 200

    assert owner.delete(f"/users/{ana['user_id']}").status_code == 200
    assert new_client.get("/me").status_code == 401  # removing a user revokes every key
    assert owner.delete(f"/users/{ana['user_id']}").status_code == 404
    assert [u["email"] for u in owner.get("/users").json() if not u["disabled"]] == [
        "owner@acme.example.com"
    ]


def test_http_role_and_validation_errors(app, auth):
    t = make_tenant(auth, "acme")
    owner = TestClient(app, headers=t.h)
    admin = owner.post("/users", json={"email": "ad@acme.example.com", "role": "admin"}).json()
    admin_c = TestClient(app, headers=Tenant.headers(admin["api_key"]))
    assert (
        admin_c.post("/users", json={"email": "o@acme.example.com", "role": "owner"}).status_code
        == 403
    )
    assert owner.post("/users", json={"email": "bad", "role": "member"}).status_code == 422
    assert (
        owner.post("/users", json={"email": "ok@acme.example.com", "role": "root"}).status_code
        == 422
    )
    assert (
        owner.post("/users", json={"email": "ad@acme.example.com"}).status_code == 422
    )  # duplicate
    assert owner.post("/keys", json={"name": ""}).status_code == 422
    assert owner.post("/keys", json={"name": "x", "expires_in_days": 0}).status_code == 422
    assert owner.delete("/keys/not-an-id").status_code == 404
    assert owner.delete("/users/not-an-id").status_code == 404
