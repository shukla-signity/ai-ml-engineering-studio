"""Credential storage, testing, activation and audit, against a real database and a fake
provider network."""

import psycopg
import pytest
from pydantic import SecretStr

from studio.auth import Forbidden
from studio.config import Settings
from studio.llm.config import (
    ConfigError,
    LLMConfigManager,
    LLMCredentialInvalid,
    LLMNotConfigured,
    NotFound,
    SecretsNotConfigured,
)
from studio.llm.crypto import SecretsError, generate_master_key
from tests.conftest import make_tenant
from tests.llm_fakes import KEY, Router, anthropic_reply, error, models_reply, openai_reply

CLAUDE, GROK = "api.anthropic.com", "api.x.ai"


@pytest.fixture
def router():
    r = Router()
    r.script(CLAUDE, anthropic_reply({"ok": True}))
    r.script(GROK, openai_reply({"ok": True}))
    return r


@pytest.fixture
def mgr(clean_db, router):
    return LLMConfigManager(clean_db, Settings(), router.transport)


@pytest.fixture
def acme(auth):
    return make_tenant(auth, "acme")


@pytest.fixture
def member(auth, acme):
    _, key = auth.create_user(acme.owner, "m@acme.example.com", "member")
    return auth.authenticate(key.plaintext)


def dump(dsn: str) -> str:
    """Every table this feature owns, as one string: nothing secret may appear in it."""
    with psycopg.connect(dsn) as conn:
        rows = []
        for table in ("llm_credentials", "llm_active_config", "llm_config_audit"):
            rows += conn.execute(f"SELECT * FROM {table}").fetchall()  # noqa: S608
    return repr(rows)


def test_a_credential_is_stored_encrypted_and_shown_only_as_a_hint(mgr, acme, clean_db):
    v = mgr.create_credential(acme.owner, "anthropic", KEY, "main")
    assert v["key_hint"] == KEY[-4:] and v["status"] == "active" and v["provider"] == "anthropic"
    assert KEY not in repr(v) and KEY not in repr(mgr.list_credentials("acme"))
    with psycopg.connect(clean_db) as conn:
        ct, nonce, version = conn.execute(
            "SELECT ciphertext, nonce, key_version FROM llm_credentials"
        ).fetchone()
    assert KEY.encode() not in bytes(ct) and len(nonce) == 12 and version == 1
    assert KEY not in dump(clean_db)
    assert mgr.audit_log("acme")[0]["action"] == "created"


def test_without_a_master_key_nothing_can_be_stored(clean_db, acme):
    mgr = LLMConfigManager(clean_db, Settings(secrets_key=None))
    assert not mgr.secrets_ready
    with pytest.raises(SecretsNotConfigured):
        mgr.create_credential(acme.owner, "anthropic", KEY)
    mgr = LLMConfigManager(clean_db, Settings(secrets_key=SecretStr("")))
    assert not mgr.secrets_ready
    with psycopg.connect(clean_db) as conn:
        assert conn.execute("SELECT count(*) FROM llm_credentials").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("provider", "key"),
    [("nope", KEY), ("anthropic", ""), ("anthropic", None), ("anthropic", "short"),
     ("anthropic", "has a space in it 1234567"), ("anthropic", "x" * 600)],
)  # fmt: skip
def test_invalid_credentials_are_refused(mgr, acme, provider, key):
    with pytest.raises(ConfigError):
        mgr.create_credential(acme.owner, provider, key)
    assert mgr.list_credentials("acme") == []


def test_ollama_needs_no_key(mgr, acme):
    v = mgr.create_credential(acme.owner, "ollama", None, "local")
    assert v["key_hint"] == "" and v["status"] == "active"


def test_members_cannot_change_provider_settings(mgr, acme, member):
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    for action in (
        lambda: mgr.create_credential(member, "anthropic", KEY),
        lambda: mgr.rotate_credential(member, cred, KEY),
        lambda: mgr.remove_credential(member, cred),
        lambda: mgr.test(member, cred, "m"),
        lambda: mgr.activate(member, "intent", cred, "m"),
        lambda: mgr.deactivate(member, "intent"),
    ):
        with pytest.raises(Forbidden):
            action()
    assert mgr.active("acme")["intent"] is None  # members can still *see* the active config


def test_rotate_replaces_the_key_and_revives_an_invalid_credential(mgr, acme, router):
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    mgr.mark_invalid("acme", cred, "provider_auth")
    assert mgr.list_credentials("acme")[0]["status"] == "invalid"
    new_key = "sk-new-key-abcdefghijklmnop9999"
    v = mgr.rotate_credential(acme.owner, cred, new_key)
    assert v["status"] == "active" and v["key_hint"] == "9999" and v["last_error_code"] is None
    mgr.list_models("acme", cred)
    assert router.requests[-1].headers["x-api-key"] == new_key  # the new key is the one used
    assert [a["action"] for a in mgr.audit_log("acme")][:2] == ["rotated", "invalidated"]


def test_ollama_has_no_key_to_rotate(mgr, acme):
    cred = mgr.create_credential(acme.owner, "ollama", None)["credential_id"]
    with pytest.raises(ConfigError):
        mgr.rotate_credential(acme.owner, cred, KEY)


def test_removal_deletes_the_secret_and_switches_off_what_used_it(mgr, acme, clean_db, router):
    a = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    g = mgr.create_credential(acme.owner, "grok", KEY)["credential_id"]
    mgr.activate(acme.owner, "intent", a, "claude-x", [{"credential_id": g, "model": "grok-x"}])

    out = mgr.remove_credential(acme.owner, g)  # a fallback: pruned, primary stays
    assert out["deactivated"] == []
    assert mgr.active("acme")["intent"]["fallbacks"] == 0
    out = mgr.remove_credential(acme.owner, a)  # the primary: the feature switches off
    assert out["deactivated"] == ["intent"]
    assert mgr.active("acme")["intent"] is None
    assert mgr.list_credentials("acme") == []
    with psycopg.connect(clean_db) as conn:
        row = conn.execute(
            "SELECT status, ciphertext, nonce, key_hint FROM llm_credentials WHERE id = %s", (a,)
        ).fetchone()
    assert row == ("removed", None, None, "")  # a tombstone, with no secret left
    with pytest.raises(NotFound):
        mgr.list_models("acme", a)
    with pytest.raises(LLMNotConfigured):
        mgr.resolve("acme", "intent")


# ---- testing a connection ---------------------------------------------------------------


def test_a_good_connection_test_checks_the_key_then_the_model(mgr, acme, router):
    router.script(CLAUDE, models_reply("claude-x"), anthropic_reply({"ok": True}))
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    res = mgr.test(acme.owner, cred, "claude-x")
    assert res.ok and res.models_found == 1
    assert [s["step"] for s in res.steps] == ["list_models", "structured_output"]
    assert "does not show" in res.view()["note"]
    assert mgr.list_credentials("acme")[0]["last_tested_at"] is not None
    assert mgr.audit_log("acme")[0]["action"] == "tested"


@pytest.mark.parametrize(
    ("first", "second", "code", "status"),
    [
        (error(401), None, "provider_auth", "invalid"),  # bad key: stops at the model list
        (models_reply("m"), error(404), "model_not_found", "active"),
        (models_reply("m"), error(429, headers={"retry-after": "3"}), "rate_limited", "active"),
        (models_reply("m"), error(503), "provider_unavailable", "active"),
        (models_reply("m"), anthropic_reply({"nope": 1}), "invalid_response", "active"),
    ],
)  # fmt: skip
def test_failed_tests_are_categorised_and_update_the_credential(
    mgr, acme, router, first, second, code, status
):
    router.script(CLAUDE, *(r for r in (first, second) if r is not None))
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    res = mgr.test(acme.owner, cred, "m")
    assert not res.ok and res.error_code == code
    assert KEY not in repr(res.view())
    listed = mgr.list_credentials("acme")[0]
    assert listed["status"] == status and listed["last_error_code"] == code
    if code == "rate_limited":
        assert res.retry_after == 3


def test_an_outage_during_a_test_does_not_condemn_the_key(mgr, acme, router):
    router.script(CLAUDE, error(503))
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    mgr.mark_invalid("acme", cred, "provider_auth")
    mgr.test(acme.owner, cred, "m")
    assert mgr.list_credentials("acme")[0]["status"] == "invalid"  # unchanged


def test_a_server_that_cannot_list_models_is_still_tested_on_the_model(mgr, acme, router):
    router.script(CLAUDE, error(404), anthropic_reply({"ok": True}))
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    res = mgr.test(acme.owner, cred, "claude-x")
    assert res.ok and res.models_found is None


def test_model_ids_are_validated(mgr, acme):
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    for bad in ("", " ", "a b", "../x", "m\nn", "x" * 201):
        with pytest.raises(ConfigError):
            mgr.test(acme.owner, cred, bad)


# ---- activation ---------------------------------------------------------------------------


def test_activation_tests_the_model_first_and_audits(mgr, acme, router):
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    router.script(CLAUDE, models_reply("claude-x"), error(404))
    with pytest.raises(ConfigError, match="model_not_found"):
        mgr.activate(acme.owner, "intent", cred, "claude-typo")
    assert mgr.active("acme")["intent"] is None  # an untested model is never activated

    router.script(CLAUDE, models_reply("claude-x"), anthropic_reply({"ok": True}))
    view = mgr.activate(acme.owner, "intent", cred, "claude-x")
    assert view["provider"] == "anthropic" and view["model"] == "claude-x"
    assert view["source"] == "tenant" and KEY not in repr(view)
    assert mgr.audit_log("acme")[0]["action"] == "activated"
    assert mgr.list_credentials("acme")[0]["active_for"] == ["intent"]


def test_activation_validates_features_fallbacks_and_credential_state(mgr, acme):
    a = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    g = mgr.create_credential(acme.owner, "grok", KEY)["credential_id"]
    with pytest.raises(ConfigError, match="feature"):
        mgr.activate(acme.owner, "bogus", a, "m")
    with pytest.raises(ConfigError, match="twice"):
        mgr.activate(acme.owner, "intent", a, "m", [{"credential_id": a, "model": "m"}])
    with pytest.raises(ConfigError, match="at most"):
        mgr.activate(
            acme.owner, "intent", a, "m", [{"credential_id": g, "model": f"m{i}"} for i in range(4)]
        )
    mgr.mark_invalid("acme", a, "provider_auth")
    with pytest.raises(ConfigError, match="invalid"):
        mgr.activate(acme.owner, "intent", a, "m")
    with pytest.raises(NotFound):
        mgr.activate(acme.owner, "intent", "f" * 32, "m")


def test_switching_provider_changes_what_the_next_call_uses(mgr, acme):
    a = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    g = mgr.create_credential(acme.owner, "grok", KEY)["credential_id"]
    mgr.activate(acme.owner, "intent", a, "claude-x")
    assert mgr.resolve("acme", "intent")[0].provider == "anthropic"
    mgr.activate(acme.owner, "intent", g, "grok-x")
    assert [t.provider for t in mgr.resolve("acme", "intent")] == ["grok"]
    assert mgr.deactivate(acme.owner, "intent") is True
    assert mgr.deactivate(acme.owner, "intent") is False
    with pytest.raises(LLMNotConfigured):
        mgr.resolve("acme", "intent")


def test_an_invalid_key_stops_the_feature_with_a_clear_error(mgr, acme):
    a = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    mgr.activate(acme.owner, "intent", a, "claude-x")
    mgr.mark_invalid("acme", a, "provider_auth")
    with pytest.raises(LLMCredentialInvalid):
        mgr.resolve("acme", "intent")
    assert mgr.active("acme")["intent"]["status"] == "invalid"


# ---- isolation ----------------------------------------------------------------------------


def test_another_tenant_cannot_see_use_or_change_a_credential(mgr, auth, acme):
    globex = make_tenant(auth, "globex")
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    mgr.activate(acme.owner, "intent", cred, "m")
    assert mgr.list_credentials("globex") == [] and mgr.audit_log("globex") == []
    assert mgr.active("globex")["intent"] is None
    for action in (
        lambda: mgr.rotate_credential(globex.owner, cred, KEY),
        lambda: mgr.remove_credential(globex.owner, cred),
        lambda: mgr.test(globex.owner, cred, "m"),
        lambda: mgr.activate(globex.owner, "intent", cred, "m"),
        lambda: mgr.list_models("globex", cred),
    ):
        with pytest.raises(NotFound):
            action()
    assert mgr.active("acme")["intent"] is not None  # untouched


def test_ciphertext_copied_into_another_tenant_cannot_be_decrypted(mgr, auth, acme, clean_db):
    globex = make_tenant(auth, "globex")
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    with psycopg.connect(clean_db, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO llm_credentials (id, tenant_id, provider, ciphertext, nonce, "
            "key_version, key_hint, status, created_by) "
            "SELECT %s, 'globex', provider, ciphertext, nonce, key_version, key_hint, status, 'x' "
            "FROM llm_credentials WHERE id = %s",
            ("c" * 32, cred),
        )
    with pytest.raises(SecretsError):
        mgr.list_models("globex", "c" * 32)
    assert globex  # the copy lives in globex but yields nothing


def test_the_database_refuses_an_active_config_pointing_at_another_tenants_credential(
    mgr, auth, acme, clean_db
):
    make_tenant(auth, "globex")
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    with (
        psycopg.connect(clean_db, autocommit=True) as conn,
        pytest.raises(psycopg.errors.ForeignKeyViolation),
    ):
        conn.execute(
            "INSERT INTO llm_active_config (tenant_id, feature, credential_id, model, updated_by) "
            "VALUES ('globex', 'intent', %s, 'm', 'x')",
            (cred,),
        )


# ---- operator: rotating the master key; platform default -----------------------------------


def test_reencrypt_moves_rows_to_the_new_master_key(clean_db, acme, router):
    old = generate_master_key()
    new = generate_master_key()
    before = LLMConfigManager(clean_db, Settings(secrets_key=SecretStr(old)), router.transport)
    cred = before.create_credential(acme.owner, "anthropic", KEY)["credential_id"]

    after = LLMConfigManager(
        clean_db,
        Settings(
            secrets_key=SecretStr(new),
            secrets_key_version=2,
            secrets_old_keys=SecretStr(f"1:{old}"),
        ),
        router.transport,
    )
    after.list_models("acme", cred)  # old rows still readable during the transition
    assert after.reencrypt_all() == 1 and after.reencrypt_all() == 0
    with psycopg.connect(clean_db) as conn:
        assert conn.execute("SELECT key_version FROM llm_credentials").fetchone()[0] == 2
    only_new = LLMConfigManager(
        clean_db, Settings(secrets_key=SecretStr(new), secrets_key_version=2), router.transport
    )
    only_new.list_models("acme", cred)  # the old key is no longer needed


def test_platform_default_is_off_unless_the_operator_enables_it(clean_db, acme, router):
    s = Settings(
        llm_platform_default_provider="grok",
        llm_platform_default_api_key=SecretStr(KEY),
        llm_platform_default_model="grok-x",
    )
    with pytest.raises(LLMNotConfigured):
        LLMConfigManager(clean_db, s, router.transport).resolve("acme", "intent")
    on = s.model_copy(update={"llm_platform_default_enabled": True})
    mgr = LLMConfigManager(clean_db, on, router.transport)
    target = mgr.resolve("acme", "intent")[0]
    assert (target.provider, target.source, target.credential_id) == ("grok", "platform", None)
    assert mgr.active("acme")["intent"]["source"] == "platform"
    mgr.client_for("acme", target).list_models(5)
    assert router.requests[-1].headers["authorization"] == f"Bearer {KEY}"
    # a tenant's own configuration always wins
    cred = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    mgr.activate(acme.owner, "intent", cred, "claude-x")
    assert mgr.resolve("acme", "intent")[0].source == "tenant"


def test_reencrypt_does_not_overwrite_a_key_rotated_in_the_meantime(clean_db, acme, router):
    old, new = generate_master_key(), generate_master_key()
    before = LLMConfigManager(clean_db, Settings(secrets_key=SecretStr(old)), router.transport)
    cred = before.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    after = LLMConfigManager(
        clean_db,
        Settings(
            secrets_key=SecretStr(new),
            secrets_key_version=2,
            secrets_old_keys=SecretStr(f"1:{old}"),
        ),
        router.transport,
    )
    real = after._decrypt

    def decrypt_then_rotate(row):  # an admin saves a new key just after we read the old one
        plain = real(row)
        after.rotate_credential(acme.owner, cred, "sk-ant-api03-NEWKEYNEWKEYNEWKEY1234567890")
        return plain

    after._decrypt = decrypt_then_rotate
    assert after.reencrypt_all() == 0  # the newer key was kept
    after._decrypt = real
    assert real(after._row("acme", cred)) == "sk-ant-api03-NEWKEYNEWKEYNEWKEY1234567890"
