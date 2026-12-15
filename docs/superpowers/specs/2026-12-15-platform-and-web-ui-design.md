# Design: Production-grade platform — owner console, real login, React UI, bug sweep

Date: 2026-12-15 · Will be committed as `docs/superpowers/specs/2026-12-15-platform-and-web-ui-design.md`

## Context and why

The AI/ML Engineering Studio (FastAPI + Postgres + worker + Streamlit) is already multi-tenant
(Phase 4, ADR 0004): tenants → users (owner/admin/member) → API keys, isolation enforced in the DB
and tested route-by-route. But:

- There is **no platform owner**: companies are created and limited only by the operator CLI
  (`python -m studio.admin`), and the platform default LLM is set through env vars
  (`llm_platform_default_*` in `src/studio/config.py`, used by `LLMConfigManager._platform_target`).
- Company users sign in by **pasting an API key** into a Streamlit sidebar; there is no
  email/password login, no invites, no session handling.
- The UI is 8 Streamlit pages; it works but doesn't look like a product.

The user wants the project to be **production grade**: a platform owner with their own console and
settings, a proper dashboard per company (upload data, train, predict), a much better-looking UI,
and any existing bugs found and fixed. It is also a resume project, so quality and clarity of
the design matter.

## Goals
1. A **platform owner** role with its own console: create/invite companies, suspend/reactivate,
   set limits, see usage **counts**, set the **platform AI provider**, read an audit log.
2. **Real login** for everyone: email + password, revocable server-side sessions; invites by link.
3. A **new Next.js frontend** replacing Streamlit for both the company dashboard and the owner console.
4. A **bug sweep** of the existing code before building on it.

## Non-goals
- Public self-signup, billing, plans, email verification flows beyond invites.
- Branding/white-labelling, allowed-provider lists, owner-editable default limits (the user chose
  only the platform AI provider as an owner setting; default limits stay env vars).
- Support "switch into a company" access.
- Mobile app; SSO/OAuth (can come later).

## Anti-goals (would be failure even if it "works")
- The platform owner can read any company's datasets, models, predictions, rows, or AI keys.
- A company user (even an owner) can become a platform owner, or one company can see another's data.
- Login logic duplicated in two languages; the UI becoming the thing that enforces permissions.
- Explanations or numbers in the new UI that are less honest than the Streamlit pages (keep the
  "what this number means / where it stops being reliable" wording from ADR 0013).

## Decisions made with the user
- **UI stack:** new **Next.js (TypeScript) + Tailwind + shadcn/ui** frontend; FastAPI stays the backend.
- **Owner reach: counts only.** Owner sees per-company numbers (users, datasets, models, jobs,
  storage used, failed jobs, AI calls) — never contents.
- **Onboarding: owner invites.** Owner creates a company and enters the business owner's email; an
  invite link lets them set a password. No public signup page.
- **Platform settings: platform AI provider only.**
- **Who sets platform-wide LLM config:** only the platform owner, from the console.
- **AI key rule: platform default, company can override.** Every company uses the platform key
  unless its owner/admin adds its own key (which then wins, as today). The owner can turn the
  platform key off per company. Per-company AI call counts show in the console.
- **Architecture: browser → FastAPI directly with a cookie session**, both behind one domain via a
  reverse proxy (Caddy) in docker-compose. Auth and roles live only in FastAPI.

## Approaches considered (frontend ↔ backend)
| | Direct + cookie session (**chosen**) | Next.js as gateway (BFF) |
|-|-|-|
| Auth logic | one place (FastAPI) | split across TS and Python |
| Hops | browser → API | browser → Next → API |
| Exposure | FastAPI public behind proxy | FastAPI private |
| Cost | CSRF token + same-site cookie | service token, session store in Node |
Chosen because auth, roles and tenant isolation are already enforced and tested in FastAPI;
a BFF would duplicate them. (Staying on restyled Streamlit was rejected by the user: it would still
look like Streamlit.)

## Design

### Order (four sub-projects, one branch each, `feature/phase-6x-...` off `develop`)
1. **6A Bug sweep** — before anything is built on top.
2. **6B Login & sessions** (backend) — passwords, sessions, invites, CSRF.
3. **6C Platform owner** (backend) — platform_admins, console API, platform AI provider, usage, audit, suspend.
4. **6D Next.js frontend** — company dashboard + owner console; retire Streamlit.

### 6A Bug sweep
- Run the full suite, `ruff check`, and a type check (add `mypy` to dev extras, non-strict).
- Review each area (api, auth/tenancy, worker/queue, storage/datasets, ml/automl, llm, intent,
  versions/monitoring) for correctness and security bugs; each confirmed bug gets a failing test
  first, then the fix. Findings and fixes listed in the PR and in a short `docs/bug-sweep-2026-12.md`.
- No behaviour changes beyond fixes.

### 6B Login & sessions
- `users` gets `password_hash` (argon2id via `argon2-cffi`), `password_set_at`, `failed_logins`,
  `locked_until`. Emails are unique per tenant today; **login needs global uniqueness** →
  migration makes `users.email` unique case-insensitively across tenants (one person, one
  company in v1; see "left to builder" for conflicts).
- `sessions` table: id, user kind (`tenant_user` | `platform_admin`), subject id, tenant_id (null for
  owners), sha256 of token, csrf token, created/last_seen/expires (idle 12h, absolute 7d),
  revoked_at, ip, user_agent. Cookie `studio_session`: httpOnly, Secure, SameSite=Lax, path `/api`.
- CSRF: double-submit — API returns a csrf token at login/`GET /me`; state-changing requests with a
  session cookie must send `X-CSRF-Token`. Requests with `Authorization: Bearer studio_...` (API keys)
  keep working unchanged and skip CSRF.
- Endpoints: `POST /auth/login`, `POST /auth/logout`, `GET /me` (works for both kinds),
  `POST /auth/invites/accept` (token + password), `POST /auth/password` (change, needs current),
  admin-issued password reset = re-invite (no email-based reset in v1).
- Invites: `invites` table (token sha256, email, tenant, role, expires 7 days, used_at). Company
  admins invite users (replaces "create user → shows API key"); owner invites a company's first owner.
  **Email delivery:** v1 shows the invite link to the inviter to send themselves; an SMTP sender is
  optional via env (`STUDIO_SMTP_*`) — if configured, the link is also emailed.
- Rate limiting: per-IP and per-email login attempts (Postgres-backed counter, no Redis); lock the
  account 15 min after 10 failures; same generic error for every failure.
- Passwords: min 12 chars, checked against a small bundled common-password list.
- `resolve_principal` in the API accepts either a session cookie or a bearer key; the rest of the
  API and `test_every_route_is_covered` stay as they are.

### 6C Platform owner
- New `platform_admins` table (separate from `users`; no tenant). Created only by CLI:
  `python -m studio.admin create-platform-admin --email ...` (prints a one-time setup link).
  Login requires **TOTP** (`pyotp`), enrolled at first login; recovery codes shown once.
- A platform session can call **only** `/platform/*`; tenant routes reject it (and vice versa).
  New isolation test: every non-platform route returns 401/404 to a platform session; every
  `/platform/*` route rejects tenant sessions and API keys.
- `/platform/*` API:
  - `GET/POST /platform/companies` (create = tenant + owner invite), `PATCH` name/limits,
    `POST .../suspend` and `.../reactivate`.
  - `GET /platform/companies/{id}/usage` and a list view with the same counts: users, datasets,
    models, jobs by status (last 30 days), storage bytes, failed jobs, AI calls (platform vs own key).
    Implemented as aggregate SQL only — no endpoint returns any row content.
  - `GET/PUT /platform/ai-provider`: provider, model, key (encrypted with the existing
    `studio.llm.crypto` box under a reserved platform scope), "test before activate" as for tenants.
  - `PATCH /platform/companies/{id}/ai` `{platform_key_allowed: bool}`.
  - `GET /platform/audit` — every owner action (who, what, target company, when, IP).
- **Suspension:** `tenants.suspended_at`; suspended tenants' sessions and keys get 403 "workspace
  suspended", the queue stops claiming their jobs (`Queue.claim` filter), running jobs finish.
- **Storage limits:** `tenants.max_storage_bytes`; uploads/appends over quota get 413. Storage used =
  sum over `objects` for the tenant.
- **Platform AI provider:** move from env vars into a `platform_llm_config` row; env vars still work
  as a fallback for headless deploys (documented). `LLMConfigManager._platform_target` reads the row,
  and respects `tenants.platform_ai_allowed`. A company's own key still wins (existing order).
  AI calls counted per tenant & source in a small `llm_usage` counter table.
- ADR 0014 records reversing ADR 0004's "no platform admin": why it's still safe (separate table,
  TOTP, counts-only API, audit log, no path from tenant role to owner).

### 6D Next.js frontend (`web/`)
- Next.js App Router, TypeScript, Tailwind, shadcn/ui, TanStack Query, Recharts; typed client
  generated from FastAPI's OpenAPI schema (`openapi-typescript`).
- Routes:
  - `/login`, `/invite/[token]`, `/account`
  - Company: `/app` overview (live models, running jobs, recent predictions, alerts),
    `/app/datasets` (+ analysis/quality report), `/app/goal` (describe your goal → intent),
    `/app/train` (+ experiments), `/app/models` (performance, versions, promote/rollback/retrain),
    `/app/predict` (single + batch CSV), `/app/monitoring`, `/app/settings` (users & invites, API keys,
    AI provider — admin+ only).
  - Owner: `/platform` (companies table with counts), `/platform/companies/[id]`,
    `/platform/ai-provider`, `/platform/audit`.
- Needs a **`GET /datasets` list endpoint** (missing today, ADR 0013 limit).
- Keeps ADR 0013 rules: plain-text rendering of API/data strings (React escapes by default; no
  `dangerouslySetInnerHTML`), honest wording, no automatic actions, member/admin controls hidden
  but enforced server-side.
- Design: one clean system (light + dark), sidebar layout, consistent cards/tables/empty states,
  accessible charts.
- Tests: Vitest for components/logic, Playwright end-to-end against docker-compose (login, upload →
  train → predict, owner creates company → invite accepted, member cannot see admin pages).
- docker-compose adds `api`, `worker`, `web`, `caddy` services; README updated.
- **Streamlit:** removed at the end of 6D, with its AppTest tests replaced by Playwright; the
  `*_view.py` logic worth keeping (formatting, wording) is ported.

## Constraints
- Existing rules hold: only column names/stats go to an LLM; LLM proposes, backend validates,
  user confirms; LightGBM only; templated explanations; tenant never supplies provider URLs.
- Git flow: feature branch per sub-project off `develop`; user opens PRs; Postgres on 5434.
- Each sub-project ends with a summary of what was done.

## Settled after builder review (calls marked as mine)
- **Owner invites and lockout (user's decision):** the platform owner can send an owner invite only
  to a company with **no users yet** (enforced in the API and tested: an invite to a company with
  any user, active or disabled, gets 409). Recovery for a locked-out sole owner is
  **server-command only**: `python -m studio.admin password-link <email>`, written to that
  company's own audit log, which the company can see. The console has no path in. Company
  Settings suggests adding a second owner as a backup.
- **Starting point:** `origin/develop` already contains 5E, 5F and 5I (PR #29 merged). Pull it
  first; 6A starts from there.
- **Existing users (my call):** API keys keep working unchanged, members can still create their own
  keys. Existing users get a password through a set-password link: a company admin re-invites them,
  or the operator runs `python -m studio.admin password-link <email>` (logged).
- **Platform key default (my call):** `tenants.platform_ai_allowed` defaults to **true**. This fits
  "default, company can override" and changes nothing until the owner configures a key. When it is
  off and the company has no key of its own, the company Settings page says "AI turned off for
  your workspace by the platform; add your own key", which is different from "not configured".
- **Storage quota (my call):** every object counts (uploads, models, reports, logs). The quota is
  checked only at upload and append (413). Worker writes are never blocked, so a job never fails
  halfway. The quota screen shows the total, split by kind.
- **Cookies locally (my call):** `STUDIO_COOKIE_SECURE` defaults to true. `.env.example` sets it
  to false for local docker-compose over http. Caddy can serve real HTTPS when given a domain.
  The target is local compose with a config ready for production; no real domain is assumed.

## Left to the builder
- Exact table/column names, migration split, component library details, colour palette.
- Whether usage counts are computed live or cached (live first; cache if slow).
- How an email already used in two tenants is handled by the uniqueness migration (detect, fail
  the migration with a clear message listing them; dev data can be fixed by hand).

## Verification
- 6A: full `pytest`, `ruff`, `mypy` green; each fixed bug has a regression test.
- 6B/6C: pytest for login, lockout, CSRF, invite expiry/reuse, session revocation, suspension,
  storage quota, platform/tenant route separation, counts-only (no row data in any `/platform`
  response), platform AI key precedence and per-company switch.
- 6D: Vitest + Playwright flows above; manual run via `docker compose up` and screenshots.
