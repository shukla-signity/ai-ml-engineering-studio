# ADR 0008: LLM provider layer (Phase 5G)

Phase 5H will let a person describe a goal in plain language and get a proposed `TaskSpec`.
5G builds only what that needs underneath: a way to call a language model that is configurable
per workspace, and a Settings page to configure it. **Nothing in 5G calls a model for any
product purpose yet**, and nothing in training, selection or evaluation ever will: the LLM
proposes, the backend validates, AutoML picks the model, a person confirms.

## Shape
```
studio/llm/
  base.py        LLMClient protocol, the error classes, a Credential that can't be printed
  adapters/      openai_compat.py (Grok, Gemini, OpenRouter, Ollama ...), anthropic.py, http.py
  providers.py   registry: a provider is one row of data
  crypto.py      AES-256-GCM (ADR 0009)          redact.py   log scrubbing
  config.py      LLMConfigManager: credentials, tests, active config, audit
  service.py     LLMService.run(): the only call the rest of the app makes
```
Business code imports `LLMService` and a Pydantic response model. It never sees an adapter, a
URL or a key.

## Decisions
- **Plain `httpx`, no provider SDKs.** Two small adapters cover five providers. SDKs bring heavy
  dependencies and their own retry and logging behaviour, which is a place for keys to leak. Cost:
  we track API changes ourselves; the adapters are about 100 lines each and tested against
  recorded status-code scenarios.
- **Providers are data.** Adding one that speaks OpenAI's chat protocol is one registry entry.
  The registry holds endpoints and capabilities, never model names: models are discovered with the
  tenant's own key (`list_models`) or typed in, and either way a model is tested before it can be
  activated.
- **Base URLs are fixed.** A tenant never supplies a URL (that would be server-side request
  forgery through our server). Ollama's address is the operator's `STUDIO_OLLAMA_URL`. Redirects
  are not followed, so a key is never re-sent to another host.
- **Structured output, then validation anyway.** Claude: a forced tool call. Gemini and Grok:
  `response_format: json_schema`. OpenRouter and Ollama: JSON mode with the schema in the prompt.
  Whatever the provider promises, the reply is validated with Pydantic. One malformed reply gets
  one re-ask that says what was wrong; a second is an error, not a guess.
- **Errors are categories, not response bodies.** `AuthError`, `ModelNotFound`, `RateLimited`
  (with `retry_after`), `Timeout`, `ProviderUnavailable`, `InvalidResponse`, `BadRequest`. A
  message is built from the HTTP status and the provider's short error *code*, never its text, so
  an echoed header or key cannot reach a log or a client.
- **Retries and fallback.** Rate limits, timeouts and outages are retried (3 attempts, backoff
  honouring `Retry-After`, capped). A fallback provider is optional and explicit per feature, and
  is used only for those same errors, never when a key is rejected or an answer is malformed (the
  same prompt would only go to a second third party). Each use is audited.
- **A rejected key at run time** marks the credential `invalid`, audits it and raises
  `llm_credential_invalid` (HTTP 409); with nothing configured it is `llm_not_configured`. 5H's
  endpoints will surface these so the UI can offer the guided form. Nothing in progress is lost.
- **Per tenant, per feature.** `llm_active_config` is keyed by `(tenant, feature)`; only
  `intent` exists. An operator may enable a platform default provider from the environment
  (off by default, and a tenant's own configuration always wins), because using it sends the
  tenant's column names and statistics to a provider they did not pick.
- **Roles.** Owner/admin add, replace, remove, test and activate. Every member can see which
  provider and model are in use. Platform operators have no API to read a tenant's key either.
- **Activation tests first.** The model and each fallback pass a real structured-output call
  before they are stored.

## Known limits
- Endpoints and the OpenAI-compatible Gemini base URL were written from provider documentation
  and tested against mocks only. Run `scripts/llm_smoke.py` with your own key before relying on a
  provider; this is never part of CI.
- Model discovery depends on each provider's list endpoint; if one has none, type the model id.
- The Settings page offers one fallback; the API accepts up to three.
- Streamlit has no per-user session auth of its own: the UI holds the API key you paste in the
  sidebar, exactly as before.
