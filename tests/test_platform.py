"""The platform owner console: sign-in with TOTP, strict separation from companies, counts only,
suspension, storage quota, and the platform AI provider."""

import io
import time

import psycopg
import pyotp
import pytest
from fastapi.testclient import TestClient

from studio import admin
from studio.api.main import create_app
from studio.config import Settings
from studio.llm.config import LLMConfigManager, LLMNotConfigured
from studio.llm.service import LLMService
from tests.conftest import Tenant, make_tenant
from tests.llm_fakes import KEY, Router, models_reply, openai_reply
from tests.test_train import make_df

PW = "owner console passphrase"
ORIGIN = "https://testserver"
OWNER = "boss@platform.example.com"
GROK = "api.x.ai"


def code_for(secret: str, offset: int = 0) -> str:
    """A valid authenticator code; ``offset`` steps ahead gives a fresh one (a code can't be
    used twice, and the server accepts one step of clock drift)."""
    return pyotp.TOTP(secret).at(int(time.time()) + 30 * offset)


@pytest.fixture
def router():
    return Router()


@pytest.fixture
def app(clean_db, storage_root, router, monkeypatch):
    monkeypatch.setenv("STUDIO_LOGIN_MAX_FAILURES_EMAIL", "3")
    monkeypatch.setenv("STUDIO_QUALITY_ON_UPLOAD", "false")
    return create_app(storage_root, clean_db, llm_transport=router.transport)


@pytest.fixture
def repo(app, clean_db):
    s = Settings()
    llm = LLMConfigManager(clean_db, s)
    from studio.login import LoginRepo
    from studio.platform import PlatformRepo

    return PlatformRepo(clean_db, s, llm, LoginRepo(clean_db, s))


def browser(app) -> TestClient:
    return TestClient(app, base_url=ORIGIN)


@pytest.fixture
def console(app, repo):
    """The owner, signed in. ``.secret`` and ``.recovery`` are what setup produced."""
    _, token = repo.create_admin_link(OWNER)
    c = browser(app)
    start = c.post("/platform/auth/setup/start", json={"token": token, "password": PW})
    assert start.status_code == 200, start.text
    secret = start.json()["secret"]
    done = c.post("/platform/auth/setup/confirm", json={"token": token, "code": code_for(secret)})
    assert done.status_code == 200, done.text
    c.headers["X-CSRF-Token"] = done.json()["csrf_token"]
    c.secret, c.recovery, c.link_token = secret, done.json()["recovery_codes"], token
    return c


@pytest.fixture
def acme(auth):
    return make_tenant(auth, "acme")


@pytest.fixture
def acme_api(app, acme):
    return TestClient(app, headers=acme.h, base_url=ORIGIN)


def all_companies(console):
    return console.get("/platform/companies").json()["companies"]


def acme_row(console):
    return next(c for c in all_companies(console) if c["id"] == "acme")


def new_company(console, **kw):
    body = {"id": "initech", "name": "Initech", "owner_email": "ceo@initech.example.com", **kw}
    return console.post("/platform/companies", json=body)


# ---- setting up and signing in ----------


def test_setup_gives_a_session_and_eight_one_time_recovery_codes(console, clean_db):
    assert console.get("/platform/me").json()["email"] == OWNER
    assert len(console.recovery) == 8 and len(set(console.recovery)) == 8
    with psycopg.connect(clean_db) as conn:
        dump = repr(conn.execute("SELECT * FROM platform_admins").fetchall())
    assert console.secret not in dump and console.recovery[0] not in dump and PW not in dump
    again = browser(console.app).post(
        "/platform/auth/setup/start", json={"token": console.link_token, "password": PW}
    )
    assert again.status_code == 422  # the link is spent


def test_setup_needs_a_working_authenticator_and_a_strong_password(app, repo):
    _, token = repo.create_admin_link(OWNER)
    c = browser(app)
    weak = c.post("/platform/auth/setup/start", json={"token": token, "password": "short"})
    assert weak.status_code == 422
    early = c.post("/platform/auth/setup/confirm", json={"token": token, "code": "123456"})
    assert early.status_code == 422  # no password yet
    secret = c.post("/platform/auth/setup/start", json={"token": token, "password": PW}).json()
    wrong = c.post("/platform/auth/setup/confirm", json={"token": token, "code": "000000"})
    assert wrong.status_code == 422
    assert "otpauth://totp/" in secret["otpauth_uri"]
    ok = c.post(
        "/platform/auth/setup/confirm", json={"token": token, "code": code_for(secret["secret"])}
    )
    assert ok.status_code == 200


def test_login_needs_password_and_a_fresh_code(app, console):
    c = browser(app)
    body = {"email": OWNER.upper(), "password": PW}
    assert c.post("/platform/auth/login", json={**body, "code": "000000"}).status_code == 401
    bad_pw = {"email": OWNER, "password": PW + "x", "code": code_for(console.secret, 1)}
    assert c.post("/platform/auth/login", json=bad_pw).status_code == 401
    ok = c.post("/platform/auth/login", json={**body, "code": code_for(console.secret, 1)})
    assert ok.status_code == 200 and ok.json()["csrf_token"]
    # the same code can't be used a second time
    replay = c.post("/platform/auth/login", json={**body, "code": code_for(console.secret, 1)})
    assert replay.status_code == 401


def test_every_login_failure_looks_the_same(app, console):
    c = browser(app)
    seen = set()
    for body in (
        {"email": OWNER, "password": "nope nope nope", "code": "000000"},
        {"email": "ghost@platform.example.com", "password": PW, "code": "000000"},
        {"email": OWNER, "password": PW, "code": ""},
    ):
        r = c.post("/platform/auth/login", json=body)
        seen.add((r.status_code, r.text))
    assert len(seen) == 1 and next(iter(seen))[0] == 401


def test_a_recovery_code_works_once(app, console):
    c, code = browser(app), console.recovery[0]
    body = {"email": OWNER, "password": PW, "code": code}
    assert c.post("/platform/auth/login", json=body).status_code == 200
    assert browser(app).post("/platform/auth/login", json=body).status_code == 401


def test_repeated_failures_lock_the_console_login(app, console):
    c = browser(app)
    body = {"email": OWNER, "password": PW, "code": "000000"}
    assert [c.post("/platform/auth/login", json=body).status_code for _ in range(4)] == [
        401, 401, 401, 429,
    ]  # fmt: skip
    good = {**body, "code": code_for(console.secret, 1)}
    assert c.post("/platform/auth/login", json=good).status_code == 429


def test_console_changes_need_the_csrf_token(console):
    token = console.headers.pop("X-CSRF-Token")
    assert console.get("/platform/companies").status_code == 200
    assert new_company(console).status_code == 403
    console.headers["X-CSRF-Token"] = token
    assert new_company(console).status_code == 201


def test_logout_ends_the_console_session(app, console):
    stolen = console.cookies.get("studio_session")
    assert console.post("/platform/auth/logout").status_code == 200
    replay = browser(app)
    replay.cookies.set("studio_session", stolen)
    assert replay.get("/platform/me").status_code == 401


def test_the_operator_command_resets_an_owner_and_ends_their_sessions(app, console, repo):
    repo.create_admin_link(OWNER)  # what `create-platform-admin` does for an existing owner
    assert console.get("/platform/me").status_code == 401
    r = browser(app).post(
        "/platform/auth/login",
        json={"email": OWNER, "password": PW, "code": code_for(console.secret, 1)},
    )
    assert r.status_code == 401  # password and authenticator were cleared


# ---- companies and owners never mix ----------


def platform_routes(app):
    out = []
    for route in app.routes:
        path = getattr(route, "path", "")
        if path.startswith("/platform"):
            out += [(m, path) for m in sorted(route.methods - {"HEAD", "OPTIONS"})]
    return out


PUBLIC = {
    ("POST", "/platform/auth/login"),
    ("POST", "/platform/auth/setup/start"),
    ("POST", "/platform/auth/setup/confirm"),
}


def test_every_console_route_rejects_company_sessions_and_api_keys(app, acme, console):
    bearer = TestClient(app, headers=acme.h, base_url=ORIGIN)
    token = bearer.post("/invites", json={"email": "m@acme.example.com"}).json()["token"]
    member = browser(app)
    ok = member.post("/auth/invites/accept", json={"token": token, "password": PW + "1"})
    member.headers["X-CSRF-Token"] = ok.json()["csrf_token"]
    routes = [r for r in platform_routes(app) if r not in PUBLIC]
    assert len(routes) >= 14
    for client in (bearer, member, browser(app)):
        for method, path in routes:
            url = path.replace("{tenant_id}", "acme")
            r = client.request(method, url, json={} if method != "GET" else None)
            assert r.status_code == 401, (method, path, r.status_code)


def test_a_console_session_gets_nothing_from_company_routes(app, console, acme_api):
    for path in ("/me", "/datasets/" + "0" * 32, "/models", "/users", "/keys", "/llm/active"):
        assert console.get(path).status_code == 401, path
    assert console.post("/keys", json={"name": "x"}).status_code == 401


def test_an_api_key_header_beats_a_console_cookie_and_fails(console, acme):
    r = console.get("/platform/companies", headers=acme.h)
    assert r.status_code == 401


# ---- creating companies ----------


def test_creating_a_company_gives_an_owner_invite_link_and_nothing_else(app, console):
    r = new_company(console, max_storage_bytes=5_000_000)
    assert r.status_code == 201, r.text
    link = r.json()["invite_link"]
    assert link.startswith("http") and "/invite/" in link
    company = r.json()["company"]
    assert (company["id"], company["users"], company["has_users"]) == ("initech", 0, False)
    assert company["max_storage_bytes"] == 5_000_000 and company["invite_pending"] is True
    token = link.rsplit("/", 1)[1]
    b = browser(app)
    me = b.post("/auth/invites/accept", json={"token": token, "password": PW + "2"})
    assert (me.json()["tenant"], me.json()["role"]) == ("initech", "owner")
    listed = {c["id"]: c for c in all_companies(console)}
    assert listed["initech"]["users"] == 1


def test_company_creation_is_validated(console, acme):
    assert new_company(console, id="Bad Id").status_code == 422
    assert new_company(console, owner_email="nope").status_code == 422
    assert new_company(console, owner_email=acme.owner.email).status_code == 422
    assert new_company(console).status_code == 201
    assert new_company(console).status_code == 409
    assert new_company(console, id="default", owner_email="x@y.example.com").status_code == 409
    assert console.get("/platform/companies/initech2/usage").status_code == 404


def test_an_owner_invite_is_only_for_a_company_with_no_users(app, console, acme):
    assert console.post(
        "/platform/companies/acme/owner-invite", json={"email": "evil@x.example.com"}
    ).status_code == 409  # fmt: skip
    new_company(console)
    ok = console.post(
        "/platform/companies/initech/owner-invite", json={"email": "ceo2@initech.example.com"}
    )
    assert ok.status_code == 201 and "/invite/" in ok.json()["invite_link"]
    # once anyone has joined, even if they were later disabled, the console can't add an owner
    token = ok.json()["invite_link"].rsplit("/", 1)[1]
    b = browser(app)
    b.post("/auth/invites/accept", json={"token": token, "password": PW + "3"})
    assert console.post(
        "/platform/companies/initech/owner-invite", json={"email": "x@initech.example.com"}
    ).status_code == 409  # fmt: skip
    assert console.post(
        "/platform/companies/nope/owner-invite", json={"email": "x@y.example.com"}
    ).status_code == 404  # fmt: skip


# ---- counts only ----------


def test_the_console_sees_counts_and_never_a_companys_contents(console, acme_api, worker):
    csv = make_df().to_csv(index=False).encode()
    name = "secret-customer-list.csv"
    ds = acme_api.post("/datasets", files={"file": (name, io.BytesIO(csv), "text/csv")}).json()
    acme_api.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression"},
    )
    assert worker.run_once() is True
    acme_api.post("/users", json={"email": "private.person@acme.example.com", "role": "member"})
    acme_api.post("/llm/credentials", json={"provider": "anthropic", "api_key": KEY})
    seen = []
    for path in ("/platform/companies", "/platform/companies/acme/usage", "/platform/audit"):
        r = console.get(path)
        assert r.status_code == 200
        seen.append(r.text)
    everything = " ".join(seen)
    # column names are checked quoted: "spend" would otherwise match "suspended"
    leaks = (name, '"spend"', '"age"', '"city"', "private.person", "owner@acme", KEY, "sk-test")
    for secret in leaks:
        assert secret not in everything, secret
    row = acme_row(console)
    assert (row["users"], row["datasets"], row["models"]) == (2, 1, 1)
    assert row["storage_bytes"] > 0 and row["jobs_30d"] >= 1 and row["jobs_failed_30d"] == 0
    usage = console.get("/platform/companies/acme/usage").json()
    assert {k["kind"] for k in usage["storage_by_kind"]} >= {"datasets"}
    assert usage["jobs_by_status_30d"]["done"] >= 1
    assert "default" not in {
        c["id"] for c in console.get("/platform/companies").json()["companies"]
    }


# ---- suspension and quota ----------


def test_a_suspended_company_is_locked_out_and_its_jobs_wait(console, acme_api, worker, app):
    csv = make_df().to_csv(index=False).encode()
    ds = acme_api.post("/datasets", files={"file": ("d.csv", io.BytesIO(csv), "text/csv")}).json()
    token = acme_api.post("/invites", json={"email": "m@acme.example.com"}).json()["token"]
    b = browser(app)
    b.post("/auth/invites/accept", json={"token": token, "password": PW + "4"})
    sus = console.post("/platform/companies/acme/suspend")
    assert sus.status_code == 200 and sus.json()["suspended"] is True
    for client in (acme_api, b):
        r = client.get("/datasets/" + ds["dataset_id"])
        assert r.status_code == 403 and "suspended" in r.json()["detail"]
    assert acme_api.get("/me").json()["suspended"] is True  # the app can explain why
    # a job that was already waiting is not started
    job_id = worker.queue.enqueue("noop", {}, tenant_id="acme")
    assert worker.run_once() is False
    assert worker.queue.get_job(job_id)["status"] == "todo"
    again = console.post("/platform/companies/acme/reactivate")
    assert again.json()["suspended"] is False
    assert acme_api.get("/datasets/" + ds["dataset_id"]).status_code == 200
    assert b.get("/datasets/" + ds["dataset_id"]).status_code == 200


def test_other_companies_are_not_affected_by_a_suspension(console, acme, auth, app):
    globex = make_tenant(auth, "globex")
    console.post("/platform/companies/acme/suspend")
    assert TestClient(app, headers=globex.h).get("/models").status_code == 200


def test_the_storage_quota_stops_uploads_and_appends_only(console, acme_api):
    csv = make_df().to_csv(index=False).encode()

    more = make_df(seed=1).to_csv(index=False).encode()  # different rows, so an append is real

    def up(path="/datasets"):
        data = more if path.endswith("/append") else csv
        return acme_api.post(path, files={"file": ("d.csv", io.BytesIO(data), "text/csv")})

    first = up()
    assert first.status_code == 201
    ds = first.json()["dataset_id"]
    used = console.get("/platform/companies/acme/usage").json()["storage_bytes"]
    patched = console.patch("/platform/companies/acme", json={"max_storage_bytes": used + 10})
    assert patched.status_code == 200 and patched.json()["max_storage_bytes"] == used + 10
    r = up()
    assert r.status_code == 413 and "storage quota" in r.json()["detail"]
    assert up(f"/datasets/{ds}/append").status_code == 413
    assert acme_api.get(f"/datasets/{ds}").status_code == 200  # reading and training go on
    console.patch("/platform/companies/acme", json={"max_storage_bytes": None})
    assert up().status_code == 201


def test_limits_can_be_changed_and_cleared_and_are_validated(console, acme):
    r = console.patch(
        "/platform/companies/acme", json={"max_concurrent_jobs": 7, "name": "Acme Co"}
    )
    assert (r.json()["max_concurrent_jobs"], r.json()["name"]) == (7, "Acme Co")
    assert console.patch("/platform/companies/acme", json={"max_queued_jobs": 0}).status_code == 422
    assert console.patch("/platform/companies/acme", json={}).status_code == 422
    assert console.patch("/platform/companies/nope", json={"name": "x"}).status_code == 404
    cleared = console.patch("/platform/companies/acme", json={"max_concurrent_jobs": None})
    assert cleared.json()["max_concurrent_jobs"] is None
    assert console.patch("/platform/companies/default", json={"name": "x"}).status_code == 404


# ---- the platform AI provider ----------


@pytest.fixture
def grok_ok(router):
    router.script(GROK, models_reply("g"), openai_reply({"ok": True}))


def test_the_platform_provider_must_pass_a_test_before_it_can_be_turned_on(
    console, grok_ok, router
):
    assert console.get("/platform/ai-provider").json()["configured"] is False
    saved = console.put(
        "/platform/ai-provider", json={"provider": "grok", "model": "g", "api_key": KEY}
    )
    assert saved.status_code == 200
    view = saved.json()
    assert view["enabled"] is False and view["key_hint"] == KEY[-4:] and KEY not in saved.text
    assert console.post("/platform/ai-provider/enabled", json={"enabled": True}).status_code == 422
    assert console.post("/platform/ai-provider/test").json()["ok"] is True
    on = console.post("/platform/ai-provider/enabled", json={"enabled": True})
    assert on.json()["enabled"] is True and KEY not in on.text
    # saving a change switches it off again until it is re-tested
    again = console.put("/platform/ai-provider", json={"provider": "grok", "model": "g2"})
    assert again.json()["enabled"] is False and again.json()["key_hint"] == KEY[-4:]
    assert KEY not in console.get("/platform/ai-provider").text
    assert KEY not in console.get("/platform/audit").text


def test_a_provider_that_needs_a_key_is_refused_without_one(console):
    r = console.put("/platform/ai-provider", json={"provider": "grok", "model": "g"})
    assert r.status_code == 422


def enable_platform(console, router):
    router.script(GROK, models_reply("g"), openai_reply({"ok": True}))
    console.put("/platform/ai-provider", json={"provider": "grok", "model": "g", "api_key": KEY})
    assert console.post("/platform/ai-provider/test").json()["ok"] is True
    console.post("/platform/ai-provider/enabled", json={"enabled": True})


def test_companies_use_the_platform_provider_by_default_and_their_own_key_wins(
    console, acme, clean_db, router
):
    from pydantic import BaseModel

    class Answer(BaseModel):
        n: int

    enable_platform(console, router)
    mgr = LLMConfigManager(clean_db, Settings(), router.transport)
    svc = LLMService(mgr, sleep=lambda s: None)
    router.script(GROK, openai_reply({"n": 1}))
    r = svc.run("acme", "intent", [{"role": "user", "content": "q"}], Answer)
    assert (r.source, r.provider) == ("platform", "grok")
    # the platform key, not a company key, went out
    assert KEY in router.to(GROK)[-1].headers["authorization"]
    cred = mgr.create_credential(acme.owner, "anthropic", "sk-ant-own-key-0123456789")
    from tests.llm_fakes import anthropic_reply
    from tests.llm_fakes import models_reply as mr

    router.script("api.anthropic.com", mr("c"), anthropic_reply({"ok": True}))
    mgr.activate(acme.owner, "intent", cred["credential_id"], "c", [])
    router.script("api.anthropic.com", anthropic_reply({"n": 2}))
    own = svc.run("acme", "intent", [{"role": "user", "content": "q"}], Answer)
    assert own.source == "tenant"


def test_ai_calls_are_counted_per_company_and_source_without_content(
    console, acme, clean_db, router
):
    from pydantic import BaseModel

    class Answer(BaseModel):
        n: int

    enable_platform(console, router)
    svc = LLMService(LLMConfigManager(clean_db, Settings(), router.transport), sleep=lambda s: None)
    router.script(GROK, openai_reply({"n": 1}))
    for _ in range(3):
        svc.run("acme", "intent", [{"role": "user", "content": "secret question"}], Answer)
    row = acme_row(console)
    assert (row["ai_calls_platform_30d"], row["ai_calls_own_30d"]) == (3, 0)
    with psycopg.connect(clean_db) as conn:
        assert "secret question" not in repr(conn.execute("SELECT * FROM llm_usage").fetchall())


def test_the_owner_can_turn_the_platform_provider_off_for_one_company(
    console, acme, auth, clean_db, router
):
    enable_platform(console, router)
    globex = make_tenant(auth, "globex")
    mgr = LLMConfigManager(clean_db, Settings(), router.transport)
    off = console.patch("/platform/companies/acme/ai", json={"platform_key_allowed": False})
    assert off.json()["platform_ai_allowed"] is False
    with pytest.raises(LLMNotConfigured, match="turned off for your workspace"):
        mgr.resolve("acme", "intent")
    assert mgr.resolve("globex", "intent")[0].source == "platform"  # others keep it
    assert mgr.active("acme")["intent"] is None
    console.patch("/platform/companies/acme/ai", json={"platform_key_allowed": True})
    assert mgr.resolve("acme", "intent")[0].source == "platform"
    assert globex  # created above


def test_with_nothing_configured_the_message_is_the_old_one(clean_db, acme):
    mgr = LLMConfigManager(clean_db, Settings())
    with pytest.raises(LLMNotConfigured, match="no AI provider is configured"):
        mgr.resolve("acme", "intent")


# ---- the audit log ----------


def test_every_owner_action_is_in_the_audit_log(console, acme, router):
    new_company(console)
    console.post("/platform/companies/acme/suspend")
    console.post("/platform/companies/acme/reactivate")
    console.patch("/platform/companies/acme", json={"max_queued_jobs": 9})
    console.patch("/platform/companies/acme/ai", json={"platform_key_allowed": False})
    enable_platform(console, router)
    entries = console.get("/platform/audit").json()["entries"]
    actions = [e["action"] for e in entries]
    for expected in (
        "admin.enrolled", "company.created", "company.suspended", "company.reactivated",
        "company.updated", "company.platform_ai_blocked", "ai_provider.saved",
        "ai_provider.tested", "ai_provider.enabled",
    ):  # fmt: skip
        assert expected in actions, expected
    assert all(e["actor"] in (OWNER, "operator") for e in entries)
    assert entries[0]["id"] > entries[-1]["id"]  # newest first


# ---- the operator command ----------


def test_the_operator_command_prints_a_setup_link(clean_db, monkeypatch, capsys):
    monkeypatch.setenv("STUDIO_DATABASE_URL", clean_db)
    monkeypatch.setenv("STUDIO_PUBLIC_URL", "https://studio.example.com")
    assert admin.main(["create-platform-admin", "me@example.com"]) == 0
    out = capsys.readouterr().out
    assert "https://studio.example.com/platform/setup/" in out
    assert admin.main(["create-platform-admin", "not-an-email"]) == 1
    assert Tenant  # shared import
