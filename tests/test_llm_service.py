"""LLMService: validation, the one repair re-ask, bounded retries, and fallback rules."""

import pytest
from pydantic import BaseModel

from studio.config import Settings
from studio.llm.base import AuthError, InvalidResponse, ProviderUnavailable, RateLimited
from studio.llm.config import LLMConfigManager, LLMCredentialInvalid, LLMNotConfigured
from studio.llm.service import LLMService
from tests.conftest import make_tenant
from tests.llm_fakes import KEY, Router, anthropic_reply, error, models_reply, openai_reply

CLAUDE, GROK = "api.anthropic.com", "api.x.ai"
MSGS = [{"role": "user", "content": "how many?"}]


class Answer(BaseModel):
    count: int
    unit: str


GOOD = {"count": 3, "unit": "rows"}


@pytest.fixture
def router():
    return Router()


@pytest.fixture
def world(clean_db, auth, router):
    acme = make_tenant(auth, "acme")
    mgr = LLMConfigManager(clean_db, Settings(), router.transport)
    sleeps: list[float] = []
    svc = LLMService(mgr, sleep=sleeps.append, max_attempts=3)
    router.script(CLAUDE, models_reply("c"), anthropic_reply({"ok": True}))
    router.script(GROK, models_reply("g"), openai_reply({"ok": True}))
    a = mgr.create_credential(acme.owner, "anthropic", KEY)["credential_id"]
    g = mgr.create_credential(acme.owner, "grok", KEY)["credential_id"]
    return type("W", (), {"mgr": mgr, "svc": svc, "acme": acme, "a": a, "g": g, "sleeps": sleeps})


def activate(w, router, fallback=False):
    router.script(CLAUDE, models_reply("c"), anthropic_reply({"ok": True}))
    router.script(GROK, models_reply("g"), openai_reply({"ok": True}))
    fbs = [{"credential_id": w.g, "model": "g"}] if fallback else []
    w.mgr.activate(w.acme.owner, "intent", w.a, "c", fbs)
    router.requests.clear()


def run(w):
    return w.svc.run("acme", "intent", MSGS, Answer)


def test_not_configured_raises_a_clear_error(world):
    with pytest.raises(LLMNotConfigured):
        run(world)


def test_a_valid_reply_is_validated_and_attributed(world, router):
    activate(world, router)
    router.script(CLAUDE, anthropic_reply(GOOD))
    res = run(world)
    assert res.value == Answer(count=3, unit="rows") and res.raw == GOOD
    assert (res.provider, res.model, res.fallback_used, res.repaired) == (
        "anthropic",
        "c",
        False,
        False,
    )


def test_a_reply_of_the_wrong_shape_is_re_asked_once(world, router):
    activate(world, router)
    router.script(CLAUDE, anthropic_reply({"count": "many"}), anthropic_reply(GOOD))
    res = run(world)
    assert res.repaired and res.value.count == 3
    second = router.to(CLAUDE)[1].content.decode()
    assert "did not match" in second and "count" in second  # told what was wrong


def test_still_wrong_after_the_re_ask_is_an_error_not_a_guess(world, router):
    activate(world, router)
    router.script(CLAUDE, anthropic_reply({"count": "many"}))
    with pytest.raises(InvalidResponse):
        run(world)
    assert len(router.to(CLAUDE)) == 2  # exactly one re-ask, not a loop


def test_rate_limits_are_retried_with_the_providers_delay(world, router):
    activate(world, router)
    limited = error(429, headers={"retry-after": "4"})
    router.script(CLAUDE, limited, error(529), anthropic_reply(GOOD))
    assert run(world).value.count == 3
    assert world.sleeps == [4, 2]  # retry-after honoured, then exponential backoff


def test_retries_are_bounded(world, router):
    activate(world, router)
    router.script(CLAUDE, error(429))
    with pytest.raises(RateLimited):
        run(world)
    assert len(router.to(CLAUDE)) == 3


def test_a_timeout_is_retried_too(world, router):
    import httpx

    activate(world, router)
    router.script(CLAUDE, httpx.ReadTimeout("slow"), anthropic_reply(GOOD))
    assert run(world).value.count == 3


def test_an_outage_without_a_fallback_is_a_clear_error(world, router):
    activate(world, router)
    router.script(CLAUDE, error(503))
    with pytest.raises(ProviderUnavailable):
        run(world)
    assert router.to(GROK) == []  # nothing was sent anywhere else


def test_an_outage_with_a_fallback_uses_it_and_records_that(world, router):
    activate(world, router, fallback=True)
    router.script(CLAUDE, error(503))
    router.script(GROK, openai_reply(GOOD))
    res = run(world)
    assert res.fallback_used and res.provider == "grok" and res.value.count == 3
    event = world.mgr.audit_log("acme")[0]
    assert event["action"] == "fallback_used" and event["provider"] == "grok"
    assert event["detail"] == {"after": "anthropic", "reason": "provider_unavailable"}


def test_a_rejected_key_never_triggers_a_fallback_and_disables_the_credential(world, router):
    activate(world, router, fallback=True)
    router.script(CLAUDE, error(401, "authentication_error"))
    with pytest.raises(LLMCredentialInvalid):
        run(world)
    assert router.to(GROK) == []  # the same prompt did not go to a second provider
    cred = next(c for c in world.mgr.list_credentials("acme") if c["credential_id"] == world.a)
    assert cred["status"] == "invalid" and cred["last_error_code"] == "provider_auth"
    with pytest.raises(LLMCredentialInvalid):  # and the next call fails fast, without a request
        run(world)
    assert len(router.to(CLAUDE)) == 1
    assert world.mgr.audit_log("acme")[0]["action"] == "invalidated"


def test_a_malformed_answer_never_triggers_a_fallback(world, router):
    activate(world, router, fallback=True)
    router.script(CLAUDE, anthropic_reply({"bad": 1}))
    with pytest.raises(InvalidResponse):
        run(world)
    assert router.to(GROK) == []


def test_a_bad_fallback_key_reports_the_original_outage(world, router):
    activate(world, router, fallback=True)
    router.script(CLAUDE, error(503))
    router.script(GROK, error(401))
    with pytest.raises(ProviderUnavailable):
        run(world)
    grok = next(c for c in world.mgr.list_credentials("acme") if c["credential_id"] == world.g)
    assert grok["status"] == "invalid"


def test_removing_the_credential_mid_flight_leaves_a_clear_state(world, router):
    activate(world, router)
    world.mgr.remove_credential(world.acme.owner, world.a)
    with pytest.raises(LLMNotConfigured):
        run(world)


def test_switching_provider_changes_the_next_call(world, router):
    activate(world, router)
    router.script(CLAUDE, anthropic_reply(GOOD))
    assert run(world).provider == "anthropic"
    router.script(GROK, models_reply("g"), openai_reply({"ok": True}))
    world.mgr.activate(world.acme.owner, "intent", world.g, "g")
    router.script(GROK, openai_reply(GOOD))
    assert run(world).provider == "grok"


def test_the_key_is_only_ever_sent_to_its_own_provider(world, router):
    activate(world, router, fallback=True)
    router.script(CLAUDE, error(503))
    router.script(GROK, openai_reply(GOOD))
    run(world)
    for req in router.to(CLAUDE):
        assert "authorization" not in req.headers
    for req in router.to(GROK):
        assert "x-api-key" not in req.headers
    assert KEY not in "".join(r.content.decode() for r in router.requests)  # never in a body


def test_auth_error_type_is_distinct():
    assert AuthError.code == "provider_auth" and not AuthError.fallback_ok
