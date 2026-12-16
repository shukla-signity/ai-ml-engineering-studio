# 0015: The platform owner (Phase 6C)

Status: accepted. Reverses part of ADR 0004 ("no platform-wide admin"). Design:
`docs/superpowers/specs/2026-12-15-platform-and-web-ui-design.md`.

## Why reverse it
ADR 0004 had no platform role so there was nothing for an attacker to steal. The cost was real:
no one could suspend a company, cap its storage, see that a deployment was healthy, or set the
AI provider for everyone without editing server environment variables. A product needs an
owner. The risk is kept small by what the owner can *not* do.

## What the owner can do
Create a company (and invite its first owner), set its limits and name, suspend or reactivate
it, switch the platform AI provider on or off for it, read per-company **counts** (users,
datasets, models, jobs, failed jobs, storage, AI calls), set the platform AI provider, and read
the owner audit log.

## What the owner cannot do (and how that is enforced)
- **Read any company's data, models, predictions, rows, users' emails or AI keys.** `studio.platform`
  only runs `count(*)` / `sum(size_bytes)` on company tables; a test seeds a company with named
  data and asserts none of it appears in any console response.
- **Sign in as a company user or add an owner to a company that has people.** An owner invite is
  refused (409) unless the company has no users at all. A locked-out sole owner is recovered by
  the operator on the server: `python -m studio.admin password-link <email>`, which is written
  to that company's own audit log.
- **Be reached from a company.** Platform admins are a separate table with no tenant. A company
  session or API key gets 401 on every `/platform/*` route, and a console session gets 401 on every
  company route (both swept route-by-route in tests). An `Authorization` header on a console route
  is refused.
- **Exist without a server operator.** The only way to create (or reset) an owner login is
  `python -m studio.admin create-platform-admin <email>`, which prints a one-time link.

## Sign-in
Email + password (argon2id) + a TOTP code (`pyotp`) from an authenticator app, enrolled from the
setup link. 8 one-time recovery codes are shown once. A code cannot be reused (the last accepted
time step is stored). Sessions: 1 h idle / 12 h absolute, CSRF token on every change, same login
throttling as company sign-in. The TOTP secret is encrypted with the master key
(`STUDIO_SECRETS_KEY`), so the console needs that key to be set.

## Platform AI provider
Stored in `platform_llm_config` (one row), key encrypted with the same AES-GCM box under the
reserved scope `_platform|platform`. Saving always switches it **off and untested**; it can be
turned on only after a passing test. Resolution order for a company: its own key, then the
platform provider (unless the owner blocked it for that company), then "not configured". The old
`STUDIO_LLM_PLATFORM_DEFAULT_*` environment variables remain as a fallback only while no row has
been saved. AI calls are counted per company, day and source in `llm_usage` (a number, no content).

## Suspension and storage
`tenants.suspended_at`: every request by that company's users or keys is 403 (except `/me` and
logout, so the app can explain), and workers do not claim its queued jobs; running jobs finish.
`tenants.max_storage_bytes`: every stored object counts; checked only when uploading or
appending (413), never on a worker's own writes, so a job can't fail halfway.

## Known trade-offs
- A single owner account is a single point of failure; `create-platform-admin` on an existing
  email resets it, so the operator can always recover it.
- The owner can block a company's AI and suspend it: that is power over availability, though not
  over data. Every such action is in `platform_audit` with actor and IP.
- A company's own audit log shows only the invites the owner created for it (actor "platform owner"); suspensions and limit changes are in the owner audit log only. Surfacing them to the company is a possible follow-up.
