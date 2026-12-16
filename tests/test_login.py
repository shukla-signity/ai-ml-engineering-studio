"""Email + password sign-in: sessions, CSRF, invites, throttling, recovery, audit."""

import psycopg
import pytest
from fastapi.testclient import TestClient

from studio import admin
from studio.api.main import create_app
from studio.login import check_password
from tests.conftest import make_tenant

PW = "correct horse battery"
ORIGIN = "https://testserver"  # cookies are Secure, so the test client speaks https


@pytest.fixture
def app(clean_db, storage_root, monkeypatch):
    monkeypatch.setenv("STUDIO_LOGIN_MAX_FAILURES_EMAIL", "3")
    return create_app(storage_root, clean_db)


@pytest.fixture
def acme(auth):
    return make_tenant(auth, "acme")


@pytest.fixture
def owner_api(app, acme):
    """The owner, using an API key (how a script, or the operator, would)."""
    return TestClient(app, headers=acme.h, base_url=ORIGIN)


def browser(app) -> TestClient:
    return TestClient(app, base_url=ORIGIN)


def login(b: TestClient, email: str, password: str = PW):
    return b.post("/auth/login", json={"email": email, "password": password})


def join(app, inviter: TestClient, email: str, role="member", password=PW) -> TestClient:
    """Invite ``email``, accept the link and return that person's signed-in browser."""
    token = inviter.post("/invites", json={"email": email, "role": role}).json()["token"]
    b = browser(app)
    r = b.post("/auth/invites/accept", json={"token": token, "password": password})
    assert r.status_code == 200, r.text
    b.headers["X-CSRF-Token"] = r.json()["csrf_token"]
    return b


# ---- passwords -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("password", "why"),
    [
        ("short", "at least"),
        ("a" * 300, "at most"),
        ("aaaaaaaaaaaaaaaa", "repetitive"),
        ("Password1234", "common"),
        ("QWERTYUIOP123", "common"),
        ("owner@acme.example.com", "email"),
    ],
)
def test_weak_passwords_are_refused(password, why):
    with pytest.raises(Exception, match=why):
        check_password(password, "owner@acme.example.com")


def test_a_long_unusual_passphrase_is_fine():
    assert check_password("purple tractors sing quietly") == "purple tractors sing quietly"


# ---- invite -> accept -> sign in -------------------------------------------------------


def test_invite_accept_then_sign_in_with_the_password(app, owner_api):
    b = join(app, owner_api, "ann@acme.example.com", "admin")
    me = b.get("/me").json()
    assert (me["tenant"], me["email"], me["role"], me["auth"]) == (
        "acme",
        "ann@acme.example.com",
        "admin",
        "session",
    )
    # a second browser signs in with the password alone
    other = browser(app)
    r = other.post("/auth/login", json={"email": "ANN@acme.example.com", "password": PW})
    assert r.status_code == 200 and r.json()["csrf_token"]
    assert other.get("/me").json()["email"] == "ann@acme.example.com"


def test_the_cookie_is_httponly_secure_and_samesite(app, owner_api):
    token = owner_api.post("/invites", json={"email": "a@acme.example.com"}).json()["token"]
    r = browser(app).post("/auth/invites/accept", json={"token": token, "password": PW})
    cookie = r.headers["set-cookie"].lower()
    assert "studio_session=" in cookie
    assert "httponly" in cookie and "secure" in cookie and "samesite=lax" in cookie
    assert "max-age=604800" in cookie


def test_an_invite_link_works_once_and_a_bad_password_does_not_spend_it(app, owner_api):
    token = owner_api.post("/invites", json={"email": "a@acme.example.com"}).json()["token"]
    b = browser(app)
    weak = b.post("/auth/invites/accept", json={"token": token, "password": "short"})
    assert weak.status_code == 422
    assert b.get(f"/auth/invites/{token}").json()["email"] == "a@acme.example.com"
    assert b.post("/auth/invites/accept", json={"token": token, "password": PW}).status_code == 200
    again = b.post("/auth/invites/accept", json={"token": token, "password": PW})
    assert again.status_code == 422
    assert b.get(f"/auth/invites/{token}").status_code == 404


def test_expired_and_cancelled_invites_are_dead(app, owner_api, clean_db):
    a = owner_api.post("/invites", json={"email": "a@acme.example.com"}).json()
    c = owner_api.post("/invites", json={"email": "c@acme.example.com"}).json()
    with psycopg.connect(clean_db, autocommit=True) as conn:
        conn.execute(
            "UPDATE invites SET expires_at = now() - interval '1 second' WHERE id = %s",
            (a["invite_id"],),
        )
    assert owner_api.delete(f"/invites/{c['invite_id']}").status_code == 200
    b = browser(app)
    for token in (a["token"], c["token"]):
        assert b.get(f"/auth/invites/{token}").status_code == 404
        r = b.post("/auth/invites/accept", json={"token": token, "password": PW})
        assert r.status_code == 422
    assert owner_api.get("/invites").json() == []


def test_the_database_stores_only_hashes_of_invite_and_session_tokens(app, owner_api, clean_db):
    b = join(app, owner_api, "a@acme.example.com")
    token = owner_api.post("/invites", json={"email": "z@acme.example.com"}).json()["token"]
    cookie = b.cookies.get("studio_session")
    with psycopg.connect(clean_db) as conn:
        dump = repr(conn.execute("SELECT * FROM sessions").fetchall())
        dump += repr(conn.execute("SELECT * FROM invites").fetchall())
        dump += repr(conn.execute("SELECT password_hash FROM users").fetchall())
    assert cookie and cookie not in dump and token not in dump and PW not in dump
    assert "$argon2id$" in dump


def test_inviting_is_limited_by_role(app, owner_api):
    admin_b = join(app, owner_api, "ad@acme.example.com", "admin")
    member_b = join(app, owner_api, "mem@acme.example.com", "member")
    assert member_b.post("/invites", json={"email": "x@acme.example.com"}).status_code == 403
    assert member_b.get("/invites").status_code == 403
    assert (
        admin_b.post("/invites", json={"email": "x@acme.example.com", "role": "owner"}).status_code
        == 403
    )
    assert (
        admin_b.post("/invites", json={"email": "x@acme.example.com", "role": "admin"}).status_code
        == 201
    )


def test_an_email_used_in_another_workspace_cannot_be_invited_and_says_nothing_more(
    app, owner_api, auth
):
    globex = make_tenant(auth, "globex")
    fresh = owner_api.post("/invites", json={"email": "nobody@example.com"})
    taken = owner_api.post("/invites", json={"email": globex.owner.email})
    assert fresh.status_code == 201
    assert taken.status_code == 422 and "can't be invited" in taken.json()["detail"]
    assert globex.owner.email not in taken.text


def test_reinviting_an_existing_user_resets_their_password_and_signs_them_out(app, owner_api):
    b = join(app, owner_api, "ann@acme.example.com")
    assert b.get("/me").status_code == 200
    inv = owner_api.post("/invites", json={"email": "ann@acme.example.com", "role": "admin"})
    assert inv.json()["resets_password"] is True and inv.json()["role"] == "member"
    fresh = browser(app)
    r = fresh.post(
        "/auth/invites/accept", json={"token": inv.json()["token"], "password": PW + "2"}
    )
    assert r.status_code == 200
    assert b.get("/me").status_code == 401  # the old sessions were revoked
    assert login(browser(app), "ann@acme.example.com", PW).status_code == 401
    assert fresh.get("/me").json()["role"] == "member"


def test_an_admin_cannot_reset_an_owners_password(app, owner_api, acme):
    admin_b = join(app, owner_api, "ad@acme.example.com", "admin")
    r = admin_b.post("/invites", json={"email": acme.owner.email, "role": "member"})
    assert r.status_code == 403


# ---- signing in ---------------------------------------------------------------------


def test_every_login_failure_looks_the_same(app, owner_api):
    join(app, owner_api, "ann@acme.example.com")
    owner_api.delete(f"/users/{owner_api.get('/users').json()[1]['user_id']}")  # disable ann
    join_gone = [
        {"email": "ann@acme.example.com", "password": PW},  # disabled
        {"email": "nobody@acme.example.com", "password": PW},  # unknown
        {"email": "owner@acme.example.com", "password": PW},  # no password set at all
        {"email": "", "password": ""},
    ]
    seen = set()
    for body in join_gone:
        r = browser(app).post("/auth/login", json=body)
        seen.add((r.status_code, r.text))
    assert seen == {(401, '{"detail":"wrong email or password"}')}


def test_too_many_failures_lock_out_that_email_even_for_the_right_password(app, owner_api):
    join(app, owner_api, "ann@acme.example.com")
    join(app, owner_api, "bob@acme.example.com")
    b = browser(app)
    for _ in range(3):
        assert login(b, "ann@acme.example.com", "wrong password!!").status_code == 401
    r = login(b, "ann@acme.example.com", PW)
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    # another account is unaffected, and so is a success before the limit
    assert (
        b.post("/auth/login", json={"email": "bob@acme.example.com", "password": PW}).status_code
        == 200
    )


def test_the_throttle_counts_unknown_emails_too_so_it_reveals_nothing(app):
    b = browser(app)
    codes = [
        b.post(
            "/auth/login", json={"email": "ghost@x.example.com", "password": "nope nope nope"}
        ).status_code
        for _ in range(4)
    ]
    assert codes == [401, 401, 401, 429]


def test_a_success_clears_the_failure_count(app, owner_api):
    join(app, owner_api, "ann@acme.example.com")
    b = browser(app)
    bad = {"email": "ann@acme.example.com", "password": "wrong password!!"}
    good = {"email": "ann@acme.example.com", "password": PW}
    for _ in range(2):
        b.post("/auth/login", json=bad)
    assert b.post("/auth/login", json=good).status_code == 200
    for _ in range(2):
        assert b.post("/auth/login", json=bad).status_code == 401
    assert b.post("/auth/login", json=good).status_code == 200


# ---- sessions and CSRF ------------------------------------------------------------------


def test_a_cookie_request_that_changes_things_needs_the_csrf_token(app, owner_api):
    b = join(app, owner_api, "ann@acme.example.com", "admin")
    token = b.headers.pop("X-CSRF-Token")
    assert b.get("/users").status_code == 200  # reading needs no token
    body = {"name": "k"}
    assert b.post("/keys", json=body).status_code == 403
    assert b.post("/keys", json=body, headers={"X-CSRF-Token": "x" * len(token)}).status_code == 403
    assert b.post("/keys", json=body, headers={"X-CSRF-Token": token}).status_code == 201


def test_an_api_key_needs_no_csrf_token(owner_api):
    assert owner_api.post("/keys", json={"name": "k"}).status_code == 201


def test_a_bad_bearer_key_is_not_rescued_by_a_valid_cookie(app, owner_api):
    b = join(app, owner_api, "ann@acme.example.com")
    r = b.get("/me", headers={"Authorization": "Bearer studio_" + "0" * 32 + "_" + "a" * 43})
    assert r.status_code == 401


def test_logout_ends_the_session_for_good(app, owner_api):
    b = join(app, owner_api, "ann@acme.example.com")
    stolen = b.cookies.get("studio_session")
    assert b.post("/auth/logout").status_code == 200
    replay = browser(app)
    replay.cookies.set("studio_session", stolen)
    assert replay.get("/me").status_code == 401


def test_logout_needs_the_csrf_token_too(app, owner_api):
    b = join(app, owner_api, "ann@acme.example.com")
    b.headers.pop("X-CSRF-Token")
    assert b.post("/auth/logout").status_code == 403
    assert b.get("/me").status_code == 200


def test_sessions_expire_when_idle_and_at_the_absolute_limit(app, owner_api, clean_db):
    idle, old = (join(app, owner_api, f"{n}@acme.example.com") for n in ("idle", "old"))
    with psycopg.connect(clean_db, autocommit=True) as conn:
        who = "subject_id = (SELECT id FROM users WHERE email = %s)"
        conn.execute(
            f"UPDATE sessions SET last_seen_at = now() - interval '13 hours' WHERE {who}",
            ("idle@acme.example.com",),
        )
        conn.execute(
            f"UPDATE sessions SET expires_at = now() - interval '1 second' WHERE {who}",
            ("old@acme.example.com",),
        )
    assert idle.get("/me").status_code == 401 and old.get("/me").status_code == 401


def test_removing_a_user_ends_their_sessions(app, owner_api):
    b = join(app, owner_api, "ann@acme.example.com")
    ann = next(u for u in owner_api.get("/users").json() if u["email"] == "ann@acme.example.com")
    assert b.get("/me").status_code == 200
    owner_api.delete(f"/users/{ann['user_id']}")
    assert b.get("/me").status_code == 401
    r = browser(app).post("/auth/login", json={"email": "ann@acme.example.com", "password": PW})
    assert r.status_code == 401


def test_a_session_only_reaches_its_own_tenant(app, owner_api, auth):
    globex = make_tenant(auth, "globex")
    g = TestClient(app, headers=globex.h, base_url=ORIGIN)
    ds = g.get("/models").status_code  # sanity: globex's own key works
    assert ds == 200
    b = join(app, owner_api, "ann@acme.example.com")
    assert b.get("/me").json()["tenant"] == "acme"
    assert b.get("/datasets/" + "0" * 32).status_code == 404


# ---- changing a password ------------------------------------------------------------------


def test_changing_a_password_needs_the_current_one_and_ends_other_sessions(app, owner_api):
    b = join(app, owner_api, "ann@acme.example.com")
    other = browser(app)
    other.post("/auth/login", json={"email": "ann@acme.example.com", "password": PW})
    wrong = b.post(
        "/auth/password", json={"current_password": "nope nope nope", "new_password": PW + "x"}
    )
    assert wrong.status_code == 422
    weak = b.post("/auth/password", json={"current_password": PW, "new_password": "short"})
    assert weak.status_code == 422
    ok = b.post("/auth/password", json={"current_password": PW, "new_password": PW + "x"})
    assert ok.status_code == 200
    assert b.get("/me").status_code == 200  # this session stays
    assert other.get("/me").status_code == 401  # the other one does not
    assert login(browser(app), "ann@acme.example.com", PW).status_code == 401
    assert login(browser(app), "ann@acme.example.com", PW + "x").status_code == 200


# ---- the company audit log and operator recovery -----------------------------------------------


def test_the_company_can_see_what_happened(app, owner_api):
    b = join(app, owner_api, "ann@acme.example.com")
    b.post("/auth/logout")
    log = owner_api.get("/audit").json()
    actions = [e["action"] for e in log]
    assert actions[:3] == ["logout", "invite.accepted", "invite.created"]
    assert log[2]["detail"] == {"email": "ann@acme.example.com", "role": "member"}
    assert log[2]["actor"] == "owner@acme.example.com"
    assert join(app, owner_api, "bob@acme.example.com").get("/audit").status_code == 403


@pytest.fixture
def cli(clean_db, monkeypatch, capsys):
    monkeypatch.setenv("STUDIO_DATABASE_URL", clean_db)
    monkeypatch.setenv("STUDIO_PUBLIC_URL", "https://studio.example.com/")

    def run(*argv):
        code = admin.main(list(argv))
        out = capsys.readouterr()
        return code, out.out, out.err

    return run


def test_the_operator_can_recover_a_locked_out_sole_owner_and_the_company_sees_it(
    app, cli, acme, owner_api
):
    code, out, _ = cli("password-link", "OWNER@acme.example.com")
    assert code == 0
    link = next(line.strip() for line in out.splitlines() if "/invite/" in line)
    assert link.startswith("https://studio.example.com/invite/")
    token = link.rsplit("/", 1)[1]
    b = browser(app)
    r = b.post("/auth/invites/accept", json={"token": token, "password": PW})
    assert r.status_code == 200 and r.json()["role"] == "owner"
    entry = next(e for e in owner_api.get("/audit").json() if e["action"] == "password.link_issued")
    assert entry["actor"] == "operator"
    assert owner_api.get("/me").status_code == 200  # recovering a password leaves API keys alone


def test_password_link_for_an_unknown_or_disabled_user_is_an_error(cli, owner_api, auth, app):
    code, _, err = cli("password-link", "ghost@acme.example.com")
    assert code == 1 and "no active user" in err


def test_cookies_are_secure_unless_the_operator_turns_that_off():
    from studio.config import Settings

    assert Settings(_env_file=None).cookie_secure is True


def test_one_email_can_belong_to_only_one_user_across_all_workspaces(auth, clean_db, acme):
    with pytest.raises(psycopg.errors.UniqueViolation), psycopg.connect(clean_db) as conn:
        conn.execute("INSERT INTO tenants (id, name) VALUES ('zzz', 'zzz')")
        conn.execute(
            "INSERT INTO users (id, tenant_id, email, role) VALUES (%s, 'zzz', %s, 'owner')",
            ("f" * 32, "OWNER@ACME.example.com"),
        )
