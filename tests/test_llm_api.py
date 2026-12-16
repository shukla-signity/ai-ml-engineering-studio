"""The AI provider endpoints: who may call them, what they return, and what they never show."""

import logging

import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from tests.conftest import Tenant, make_tenant
from tests.llm_fakes import KEY, Router, anthropic_reply, error, models_reply

CLAUDE = "api.anthropic.com"


@pytest.fixture
def router():
    return Router().script(
        CLAUDE, models_reply("claude-x", "claude-y"), anthropic_reply({"ok": True})
    )


@pytest.fixture
def app(clean_db, storage_root, router):
    return create_app(storage_root, clean_db, llm_transport=router.transport)


@pytest.fixture
def admin(app, auth):
    return TestClient(app, headers=make_tenant(auth, "acme").h)


@pytest.fixture
def member(app, admin):
    key = admin.post("/users", json={"email": "m@acme.example.com", "role": "member"}).json()
    return TestClient(app, headers=Tenant.headers(key["api_key"]))


def add(admin, provider="anthropic", key=KEY):
    r = admin.post("/llm/credentials", json={"provider": provider, "api_key": key, "label": "x"})
    assert r.status_code == 201, r.text
    return r.json()["credential_id"]


def test_the_whole_settings_flow_and_no_response_ever_holds_the_key(admin, router, caplog):
    caplog.set_level(logging.DEBUG)
    seen = []

    def ok(resp, status=200):
        assert resp.status_code == status, resp.text
        seen.append(resp.text)
        return resp.json()

    providers = ok(admin.get("/llm/providers"))
    assert {p["id"] for p in providers["providers"]} >= {"anthropic", "gemini", "ollama"}
    assert providers["encryption_ready"] is True
    assert providers["platform_ai"] == "none"  # nothing configured by the operator

    created = ok(
        admin.post("/llm/credentials", json={"provider": "anthropic", "api_key": KEY}), 201
    )
    cid = created["credential_id"]
    assert created["key_hint"] == KEY[-4:] and created["status"] == "active"
    assert ok(admin.get("/llm/credentials"))[0]["credential_id"] == cid

    assert ok(admin.get(f"/llm/credentials/{cid}/models"))["models"] == ["claude-x", "claude-y"]
    tested = ok(admin.post(f"/llm/credentials/{cid}/test", json={"model": "claude-x"}))
    assert tested["ok"] and [s["step"] for s in tested["steps"]] == [
        "list_models",
        "structured_output",
    ]

    router.script(CLAUDE, models_reply("claude-x"), anthropic_reply({"ok": True}))
    active = ok(admin.put("/llm/active/intent", json={"credential_id": cid, "model": "claude-x"}))
    assert active["model"] == "claude-x"
    assert ok(admin.get("/llm/active"))["intent"]["provider"] == "anthropic"

    rotated = ok(
        admin.put(f"/llm/credentials/{cid}", json={"api_key": "sk-other-key-0123456789abcd"})
    )
    assert rotated["key_hint"] == "abcd"
    actions = [e["action"] for e in ok(admin.get("/llm/audit"))]
    assert actions[:2] == ["rotated", "activated"] and "created" in actions and "tested" in actions

    assert ok(admin.delete(f"/llm/credentials/{cid}"))["deactivated"] == ["intent"]
    assert ok(admin.get("/llm/active"))["intent"] is None
    assert ok(admin.get("/llm/credentials")) == []

    everything = " ".join(seen) + caplog.text
    assert KEY not in everything and "other-key-0123456789" not in everything


def test_only_admins_manage_credentials_but_every_member_can_see_the_active_provider(admin, member):
    cid = add(admin)
    for method, path, body in [
        ("GET", "/llm/credentials", None),
        ("POST", "/llm/credentials", {"provider": "anthropic", "api_key": KEY}),
        ("PUT", f"/llm/credentials/{cid}", {"api_key": KEY}),
        ("DELETE", f"/llm/credentials/{cid}", None),
        ("GET", f"/llm/credentials/{cid}/models", None),
        ("POST", f"/llm/credentials/{cid}/test", {"model": "m"}),
        ("PUT", "/llm/active/intent", {"credential_id": cid, "model": "m"}),
        ("DELETE", "/llm/active/intent", None),
        ("GET", "/llm/audit", None),
    ]:
        r = member.request(method, path, **({"json": body} if body else {}))
        assert r.status_code == 403, (method, path, r.status_code)
    assert member.get("/llm/providers").status_code == 200
    assert member.get("/llm/active").json() == {"intent": None}
    assert len(admin.get("/llm/credentials").json()) == 1  # nothing was changed


def test_endpoints_need_an_api_key(app):
    anonymous = TestClient(app)
    assert anonymous.get("/llm/providers").status_code == 401
    assert anonymous.get("/llm/active").status_code == 401
    assert anonymous.post("/llm/credentials", json={"provider": "grok"}).status_code == 401


def test_validation_errors_never_echo_the_submitted_key(admin):
    r = admin.post("/llm/credentials", json={"provider": 5, "api_key": KEY, "label": ["x"]})
    assert r.status_code == 422 and KEY not in r.text
    r = admin.post("/llm/credentials", json={"provider": "anthropic", "api_key": KEY * 40})
    assert r.status_code == 422 and KEY not in r.text
    r = admin.post("/llm/credentials", json={"provider": "anthropic", "api_key": "short key"})
    assert r.status_code == 422 and "short key" not in r.text
    assert admin.get("/llm/credentials").json() == []


def test_other_validation_errors_still_say_where_and_why(admin):
    r = admin.post("/models/train", json={"dataset_id": "x"})
    detail = r.json()["detail"]
    assert r.status_code == 422 and isinstance(detail, list) and "msg" in detail[0]


def test_unknown_provider_and_feature_are_422(admin):
    assert (
        admin.post("/llm/credentials", json={"provider": "nope", "api_key": KEY}).status_code == 422
    )
    cid = add(admin)
    r = admin.put("/llm/active/bogus", json={"credential_id": cid, "model": "m"})
    assert r.status_code == 422 and "feature" in r.json()["detail"]
    assert admin.delete("/llm/active/intent").status_code == 404


def test_a_failed_test_is_a_result_not_an_error(admin, router):
    cid = add(admin)
    router.script(CLAUDE, error(401, "authentication_error"))
    r = admin.post(f"/llm/credentials/{cid}/test", json={"model": "claude-x"})
    body = r.json()
    assert r.status_code == 200 and body["ok"] is False and body["error_code"] == "provider_auth"
    assert admin.get("/llm/credentials").json()[0]["status"] == "invalid"


def test_provider_errors_map_to_distinct_statuses(admin, router):
    cid = add(admin)
    for response, status, code in [
        (error(401), 400, "provider_auth"),
        (error(429, headers={"retry-after": "9"}), 429, "rate_limited"),
        (error(503), 502, "provider_unavailable"),
    ]:
        router.script(CLAUDE, response)
        r = admin.get(f"/llm/credentials/{cid}/models")
        assert (r.status_code, r.json()["code"]) == (status, code)
        if status == 429:
            assert r.headers["retry-after"] == "9"
        admin.put(f"/llm/credentials/{cid}", json={"api_key": KEY})  # revive after the 401


def test_activating_an_untested_model_is_refused_with_the_reason(admin, router):
    cid = add(admin)
    router.script(CLAUDE, models_reply("claude-x"), error(404))
    r = admin.put("/llm/active/intent", json={"credential_id": cid, "model": "claude-typo"})
    assert r.status_code == 422 and "model_not_found" in r.json()["detail"]
    assert admin.get("/llm/active").json()["intent"] is None


def test_without_a_secrets_key_the_feature_says_so_and_the_rest_works(
    monkeypatch, clean_db, storage_root, auth
):
    monkeypatch.setenv("STUDIO_SECRETS_KEY", "")
    app = create_app(storage_root, clean_db)
    c = TestClient(app, headers=make_tenant(auth, "acme").h)
    assert c.get("/llm/providers").json()["encryption_ready"] is False
    r = c.post("/llm/credentials", json={"provider": "anthropic", "api_key": KEY})
    assert r.status_code == 503 and r.json()["code"] == "secrets_key_not_configured"
    assert c.get("/llm/active").status_code == 200 and c.get("/me").status_code == 200
