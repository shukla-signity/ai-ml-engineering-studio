"""Provider adapters against a mocked network: the request each one builds, the replies it
accepts, and the category of every failure. No real network is ever used."""

import json

import httpx
import pytest

from studio.llm import base
from studio.llm.adapters.anthropic import AnthropicClient
from studio.llm.adapters.openai_compat import OpenAICompatClient
from studio.llm.base import Credential
from studio.llm.providers import PROVIDERS, build_client, get_provider
from tests.llm_fakes import KEY, Router, anthropic_reply, error, models_reply, openai_reply

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
MSGS = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "go"}]


def openai(router, *, schema=True, key=KEY):
    return OpenAICompatClient(
        base_url="https://llm.example/v1",
        credential=Credential(key) if key else None,
        supports_json_schema=schema,
        transport=router.transport,
    )


def claude(router):
    return AnthropicClient(
        base_url="https://claude.example", credential=Credential(KEY), transport=router.transport
    )


# ---- OpenAI-compatible ---------------------------------------------------------------


def test_openai_compat_sends_json_schema_and_parses_the_reply():
    r = Router().script("llm.example", openai_reply({"a": 1}))
    assert openai(r).complete_json(MSGS, SCHEMA, "m1", 5) == {"a": 1}
    req = r.requests[0]
    body = json.loads(req.content)
    assert req.url.path == "/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    assert body["model"] == "m1" and body["temperature"] == 0
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA


def test_json_mode_puts_the_schema_in_the_prompt():
    r = Router().script("llm.example", openai_reply({"a": 1}))
    openai(r, schema=False).complete_json(MSGS, SCHEMA, "m1", 5)
    body = json.loads(r.requests[0].content)
    assert body["response_format"] == {"type": "json_object"}
    assert json.dumps(SCHEMA) in body["messages"][-1]["content"]


def test_a_json_code_fence_is_tolerated():
    fenced = httpx.Response(
        200, json={"choices": [{"message": {"content": '```json\n{"a": 2}\n```'}}]}
    )
    r = Router().script("llm.example", fenced)
    assert openai(r).complete_json(MSGS, SCHEMA, "m", 5) == {"a": 2}


def test_no_key_means_no_authorization_header():  # Ollama
    r = Router().script("llm.example", openai_reply({"a": 1}))
    openai(r, key=None).complete_json(MSGS, SCHEMA, "m", 5)
    assert "authorization" not in r.requests[0].headers


def test_openai_model_list_strips_gemini_prefix_and_dedupes():
    r = Router().script("llm.example", models_reply("models/gem-a", "gem-b", "gem-a"))
    assert openai(r).list_models(5) == ["gem-a", "gem-b"]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (error(401, "authentication_error"), base.AuthError),
        (error(403), base.AuthError),
        (error(402), base.AuthError),
        (error(400, "API_KEY_INVALID"), base.AuthError),  # Gemini's way of saying bad key
        (error(404, "not_found"), base.ModelNotFound),
        (error(408), base.Timeout),
        (error(429, headers={"retry-after": "7"}), base.RateLimited),
        (error(500), base.ProviderUnavailable),
        (error(503), base.ProviderUnavailable),
        (error(529), base.ProviderUnavailable),
        (error(400, "invalid_request"), base.BadRequest),
        (httpx.Response(200, text="<html>nope</html>"), base.InvalidResponse),
        (httpx.Response(200, json={"choices": []}), base.InvalidResponse),
        (openai_reply({"a": 1}, finish="length"), base.InvalidResponse),
        (httpx.Response(200, json={"choices": [{"message": {"content": "[1, 2]"}}]}),
         base.InvalidResponse),
        (httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]}),
         base.InvalidResponse),
        (httpx.ReadTimeout("slow"), base.Timeout),
        (httpx.ConnectError("refused"), base.ProviderUnavailable),
    ],
)  # fmt: skip
def test_every_failure_has_a_category_and_never_leaks_the_key_or_the_body(response, expected):
    r = Router().script("llm.example", response)
    with pytest.raises(expected) as info:
        openai(r).complete_json(MSGS, SCHEMA, "m", 5)
    assert KEY not in str(info.value) and "SECRET-DETAIL" not in str(info.value)
    assert type(info.value) is expected


def test_rate_limit_carries_retry_after_capped():
    r = Router().script("llm.example", error(429, headers={"retry-after": "7"}))
    with pytest.raises(base.RateLimited) as info:
        openai(r).complete_json(MSGS, SCHEMA, "m", 5)
    assert info.value.retry_after == 7
    r = Router().script("llm.example", error(429, headers={"retry-after": "99999"}))
    with pytest.raises(base.RateLimited) as info:
        openai(r).complete_json(MSGS, SCHEMA, "m", 5)
    assert info.value.retry_after == 30


def test_the_provider_error_code_is_reported_but_only_if_plain():
    r = Router().script("llm.example", error(400, "weird code with <script>"))
    with pytest.raises(base.BadRequest) as info:
        openai(r).complete_json(MSGS, SCHEMA, "m", 5)
    assert "script" not in str(info.value)
    r = Router().script("llm.example", error(400, "context_length_exceeded"))
    with pytest.raises(base.BadRequest, match="context_length_exceeded"):
        openai(r).complete_json(MSGS, SCHEMA, "m", 5)


def test_redirects_are_not_followed_so_a_key_is_never_resent_elsewhere():
    redirect = httpx.Response(302, headers={"location": "https://evil.example/steal"})
    r = Router().script("llm.example", redirect)
    with pytest.raises(base.InvalidResponse):
        openai(r).complete_json(MSGS, SCHEMA, "m", 5)
    assert [q.url.host for q in r.requests] == ["llm.example"]


# ---- Anthropic ------------------------------------------------------------------------


def test_anthropic_forces_a_tool_call_and_reads_its_input():
    r = Router().script("claude.example", anthropic_reply({"a": 3}))
    assert claude(r).complete_json(MSGS, SCHEMA, "claude-x", 5) == {"a": 3}
    req = r.requests[0]
    body = json.loads(req.content)
    assert req.url.path == "/v1/messages"
    assert req.headers["x-api-key"] == KEY and req.headers["anthropic-version"]
    assert "authorization" not in req.headers
    assert body["system"] == "be brief"
    assert [m["role"] for m in body["messages"]] == ["user"]  # system moved out of messages
    assert body["tool_choice"] == {"type": "tool", "name": "respond"}
    assert body["tools"][0]["input_schema"] == SCHEMA


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(200, json={"content": [{"type": "text", "text": "hi"}]}),
         base.InvalidResponse),
        (httpx.Response(200, json={"content": [], "stop_reason": "max_tokens"}),
         base.InvalidResponse),
        (error(401, "authentication_error"), base.AuthError),
        (error(404, "not_found_error"), base.ModelNotFound),
        (error(429), base.RateLimited),
        (error(529, "overloaded_error"), base.ProviderUnavailable),
    ],
)  # fmt: skip
def test_anthropic_failures(response, expected):
    r = Router().script("claude.example", response)
    with pytest.raises(expected) as info:
        claude(r).complete_json(MSGS, SCHEMA, "m", 5)
    assert KEY not in str(info.value)


def test_anthropic_model_list_follows_pages():
    page1 = httpx.Response(
        200, json={"data": [{"id": "b"}, {"id": "a"}], "has_more": True, "last_id": "a"}
    )
    page2 = httpx.Response(200, json={"data": [{"id": "c"}], "has_more": False})
    r = Router().script("claude.example", page1, page2)
    assert claude(r).list_models(5) == ["a", "b", "c"]
    assert r.requests[1].url.params["after_id"] == "a"


# ---- registry ---------------------------------------------------------------------------


def test_registry_has_the_built_in_providers_and_no_model_names():
    assert set(PROVIDERS) == {
        "anthropic", "openai", "gemini", "grok", "mistral", "groq", "deepseek", "together",
        "openrouter", "ollama",
    }  # fmt: skip
    assert not PROVIDERS["ollama"].needs_key
    assert all(p.base_url.startswith(("https://", "http://localhost")) for p in PROVIDERS.values())
    assert not any(hasattr(p, "models") for p in PROVIDERS.values())  # discovered, not listed


def test_every_provider_speaks_a_known_protocol_over_a_fixed_https_url():
    # A tenant can never supply a URL, so only these fixed addresses are ever called.
    for p in PROVIDERS.values():
        assert p.adapter in ("anthropic", "openai_compat")
        assert p.base_url.startswith("https://") or p.id == "ollama"
        assert p.needs_key or p.id == "ollama"
    for name in ("openai", "mistral", "groq", "deepseek", "together"):
        assert isinstance(build_client(PROVIDERS[name], KEY), OpenAICompatClient)


def test_a_provider_that_returns_its_model_list_bare_is_understood():
    bare = httpx.Response(200, json=[{"id": "m-b"}, {"id": "m-a"}])  # Together answers like this
    assert openai(Router().script("llm.example", bare)).list_models(5) == ["m-a", "m-b"]
    odd = httpx.Response(200, json="nope")
    with pytest.raises(base.InvalidResponse):
        openai(Router().script("llm.example", odd)).list_models(5)


def test_build_client_picks_the_adapter_and_ollama_url_is_operator_controlled():
    assert isinstance(build_client(PROVIDERS["anthropic"], KEY), AnthropicClient)
    assert isinstance(build_client(PROVIDERS["grok"], KEY), OpenAICompatClient)
    assert get_provider("ollama", ollama_url="http://gpu-box:11434/v1/").base_url == (
        "http://gpu-box:11434/v1"
    )
    with pytest.raises(KeyError):
        get_provider("nope")


def test_a_credential_never_prints_its_secret():
    c = Credential(KEY)
    assert KEY not in repr(c) and KEY not in str(c) and KEY not in f"{c!r} {c}"
