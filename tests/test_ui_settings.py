"""The Settings page, driven with Streamlit's test harness and a fake API (no server)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src" / "studio" / "ui" / "app.py"

PROVIDERS = {
    "providers": [
        {"id": "anthropic", "label": "Anthropic Claude", "needs_key": True, "note": "n"},
        {"id": "ollama", "label": "Ollama (local)", "needs_key": False, "note": "local"},
    ],
    "encryption_ready": True,
}


class FakeApi:
    def __init__(self, **state):
        self.calls: list[tuple[str, str, dict]] = []
        self.state = {"active": None, "creds": [], "audit": [], "ready": True, **state}

    def __call__(self, method, path, *, tolerate=(), **kw):
        self.calls.append((method, path, kw.get("json")))
        s = self.state
        if (method, path) == ("GET", "/llm/providers"):
            return {**PROVIDERS, "encryption_ready": s["ready"]}
        if (method, path) == ("GET", "/llm/active"):
            return {"intent": s["active"]}
        if (method, path) == ("GET", "/llm/credentials"):
            return s["creds"]
        if (method, path) == ("GET", "/llm/audit"):
            return s["audit"]
        if path.endswith("/models"):
            return (200, {"models": ["m1", "m2"]}) if tolerate else {"models": ["m1", "m2"]}
        if path.endswith("/test"):
            return 200, s.get("test", {"ok": True, "seconds": 0.4, "note": "caveat"})
        if method == "PUT" and path.startswith("/llm/active"):
            return s.get("activate", (200, {}))
        return (201, {}) if method == "POST" else {}


def page(api, me):
    from studio.ui.settings_view import render

    render(api, me)


def run(api, role="admin"):
    at = AppTest.from_function(page, args=(api, {"role": role, "email": "a@x.example"}))
    return at.run(timeout=20)


CRED = {
    "credential_id": "a" * 32,
    "provider": "anthropic",
    "provider_label": "Anthropic Claude",
    "label": "main",
    "key_hint": "9f2A",
    "status": "active",
    "last_tested_at": None,
    "last_error_code": None,
    "active_for": [],
}


def text_of(at):
    parts = [e.value for e in at.markdown] + [e.value for e in at.caption]
    parts += (
        [e.value for e in at.error] + [e.value for e in at.info] + [e.value for e in at.success]
    )
    return " ".join(parts)


def test_a_member_sees_the_active_provider_but_no_controls():
    api = FakeApi(active={"source": "tenant", "provider": "anthropic", "model": "m1",
                          "status": "active", "fallbacks": 0, "updated_at": None})  # fmt: skip
    at = run(api, role="member")
    assert not at.exception
    assert "anthropic" in text_of(at) and "Only an owner or admin" in text_of(at)
    assert not at.button and not at.text_input
    assert all(c[0] == "GET" for c in api.calls)
    assert ("GET", "/llm/credentials", None) not in api.calls  # members never ask for them


def test_without_an_encryption_key_the_page_explains_and_offers_no_form():
    at = run(FakeApi(ready=False))
    assert "STUDIO_SECRETS_KEY" in text_of(at) and not at.text_input
    assert "python -m studio.admin setup-secrets" in text_of(at)  # says exactly how to fix it


def test_an_admin_with_nothing_configured_sees_how_to_start():
    at = run(FakeApi())
    assert "No AI provider" in text_of(at)
    key_boxes = [t for t in at.text_input if t.label == "API key"]
    assert len(key_boxes) == 1 and key_boxes[0].proto.type == 1  # PASSWORD: masked
    assert key_boxes[0].value == ""  # never prefilled


def test_saving_a_key_posts_it_once_and_the_page_never_shows_it():
    api = FakeApi()
    at = run(api)
    [t for t in at.text_input if t.label == "API key"][0].set_value("sk-typed-0123456789abcdef")
    [b for b in at.button if b.label == "Save key"][0].click()
    at.run(timeout=20)
    posts = [c for c in api.calls if c[:2] == ("POST", "/llm/credentials")]
    assert len(posts) == 1 and posts[0][2]["api_key"] == "sk-typed-0123456789abcdef"
    assert "sk-typed" not in text_of(at)


def test_a_saved_credential_shows_only_its_hint_and_the_flow_reaches_activation():
    api = FakeApi(creds=[CRED], test={"ok": False, "error_code": "model_not_found",
                                      "message": "x", "retry_after": None})  # fmt: skip
    at = run(api)
    assert not at.exception
    assert "9f2A" in " ".join(e.label for e in at.expander) or any(
        "9f2A" in c.value for c in at.caption
    )
    next(b for b in at.button if b.label == "Load models").click()
    at.run(timeout=20)
    next(t for t in at.text_input if t.label == "...or enter a model id").set_value("typo-model")
    at.run(timeout=20)
    next(b for b in at.button if b.label == "Test connection").click()
    at.run(timeout=20)
    assert "does not know this model" in text_of(at)  # the categorised, plain-language reason
    next(b for b in at.button if b.label == "Save and activate").click()
    at.run(timeout=20)
    put = [c for c in api.calls if c[0] == "PUT"][0]
    assert put[1] == "/llm/active/intent" and put[2]["model"] == "typo-model"


def test_a_failed_activation_shows_the_servers_reason(monkeypatch):
    body = {"detail": "the chosen model failed its test (model_not_found)", "code": None}
    api = FakeApi(creds=[CRED], activate=(422, body))
    at = run(api)
    next(t for t in at.text_input if t.label == "...or enter a model id").set_value("m")
    at.run(timeout=20)
    next(b for b in at.button if b.label == "Save and activate").click()
    at.run(timeout=20)
    assert "failed its test" in text_of(at)


def test_an_invalid_active_key_is_called_out():
    active = {"source": "tenant", "provider": "anthropic", "model": "m", "status": "invalid",
              "fallbacks": 0, "updated_at": None}  # fmt: skip
    bad = {**CRED, "status": "invalid", "last_error_code": "provider_auth"}
    at = run(FakeApi(active=active, creds=[bad]))
    assert "replace its key" in text_of(at)


def test_the_real_app_navigates_to_settings_and_saves_a_key_through_the_api(
    monkeypatch, clean_db, storage_root, auth
):
    """The whole UI against the real API (in-process): sign in, open Settings, add a key."""
    import httpx
    from fastapi.testclient import TestClient

    from studio.api.main import create_app
    from tests.conftest import make_tenant

    tenant = make_tenant(auth, "acme")
    client = TestClient(create_app(storage_root, clean_db))
    monkeypatch.setattr(
        httpx,
        "request",
        lambda method, url, **kw: client.request(method, url.split("8000")[-1], **kw),
    )
    monkeypatch.setenv("STUDIO_API_KEY", tenant.owner_key)

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception and "acme" in " ".join(c.value for c in at.sidebar.caption)
    at.switch_page("settings_page.py").run()
    assert not at.exception, at.exception
    assert any("No AI provider" in i.value for i in at.info)
    [t for t in at.text_input if t.label == "API key"][0].set_value("sk-typed-0123456789abcdef")
    [b for b in at.button if b.label == "Save key"][0].click()
    at.run()
    assert not at.exception
    saved = client.get("/llm/credentials", headers=tenant.h).json()
    assert [c["key_hint"] for c in saved] == ["cdef"]
