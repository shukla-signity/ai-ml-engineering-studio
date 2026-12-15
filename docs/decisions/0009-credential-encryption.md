# ADR 0009: Encrypting stored provider credentials (Phase 5G)

Tenants bring their own AI provider keys. They are bearer secrets for a paid account, so a
database dump must not be enough to use them.

## Design
- **AES-256-GCM** (`cryptography`), a fresh random 96-bit nonce per encryption.
- **The master key is in the environment** (`STUDIO_SECRETS_KEY`, 32 random bytes, base64). It is
  never in the database, the repository or an API response. Create one with
  `python -m studio.admin new-secrets-key`. Without it the AI settings report `503
  secrets_key_not_configured` and the rest of the product works unchanged.
- **The associated data is `tenant_id|credential_id`.** A ciphertext copied to another tenant's
  row, or onto another credential, fails authentication instead of decrypting. A test copies a
  real row across tenants and checks it.
- **Only a hint is stored in the clear**: the last four characters, for the user to recognise a
  key. The database holds `ciphertext`, `nonce`, `key_version`, `key_hint`, `status`.
- **Decryption happens in one place**, `LLMConfigManager`, when a client is built for a call. The
  plaintext lives in a `Credential` object that prints as `Credential(***)`.
- **Write-only everywhere.** The API never returns a key. The UI uses a password field that is
  cleared on submit and never prefilled. Validation errors do not echo request values (the API's
  422 handler drops them, since FastAPI would otherwise quote a pasted key back).
- **Logging.** A log-record factory redacts anything key-shaped (`Bearer ...`, `x-api-key`,
  `sk-...`, `AIza...`, `xai-...`, this platform's own `studio_...` keys) before any handler sees
  it, and the `httpx` logger is held at WARNING. This is the last line of defence; the code does
  not log keys on purpose.
- **Removal** deletes the ciphertext and nonce and keeps a tombstone row (so the audit trail
  still points at something). A database check makes "removed" and "no ciphertext" coincide.
- **The audit table never holds key material**: who, when, action, provider, model, and small
  details (error code, which features were switched off).

## Rotation
`key_version` is stored with every row. To rotate: generate a new key, set
`STUDIO_SECRETS_KEY=<new>`, `STUDIO_SECRETS_KEY_VERSION=<n+1>` and
`STUDIO_SECRETS_OLD_KEYS=<n>:<old>`, restart, then run `python -m studio.admin reencrypt-secrets`.
Afterwards the old key can be dropped. Replacing a provider key (as opposed to the master key) is
`PUT /llm/credentials/{id}`.

## Providers and setup (added later)
The registry also lists OpenAI, Mistral, Groq, DeepSeek and Together AI. They speak the
OpenAI-compatible protocol, so each is one registry entry with a fixed https URL: a tenant still
never supplies a URL (that would let anyone point the server at internal addresses). Anything
else is normally reachable through OpenRouter. `python -m studio.admin setup-secrets` creates the
master key in `.env` when there is none and never replaces an existing one, since replacing it
would make every stored provider key unreadable.

## Known limits
- One master key in an environment variable. That is acceptable here and documented; production
  should fetch it from a KMS or vault, which is out of scope.
- Anyone who can read both the database and the server's environment can decrypt every tenant's
  keys. Tenants should use provider keys with spend limits.
- Redaction is pattern-based and cannot recognise every possible key format.
