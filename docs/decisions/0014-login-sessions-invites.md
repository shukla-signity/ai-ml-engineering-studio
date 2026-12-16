# 0014: Email + password sign-in, sessions and invites (Phase 6B)

Status: accepted. Part of the design in `docs/superpowers/specs/2026-12-15-platform-and-web-ui-design.md`.

## Decision
- People sign in with **email and password** (argon2id). The browser gets an httpOnly, SameSite=Lax
  session cookie (Secure by default; `STUDIO_COOKIE_SECURE=false` for local http). Only a SHA-256 of
  the cookie token is stored. Sessions expire after 12 h idle or 7 days, and can be revoked.
- **API keys keep working unchanged** for scripts. A key in `Authorization` is used if present and
  needs no CSRF token; a cookie request that changes data must send `X-CSRF-Token` (the token comes
  from `/auth/login` and `/me`).
- **Invites** are one-time links (7 days). A company admin creates one; accepting it sets the
  password. Re-inviting an existing user is also how a password is reset (no email-based reset).
  The link is shown to the inviter to pass on; no email is sent (SMTP is left for later).
- **One email = one user across all workspaces** (migration 0011 stops and lists duplicates).
  Inviting an address used elsewhere gets a generic refusal, so it can't be used to probe customers.
- **Throttling** in Postgres: 10 failures per email and 50 per address in 15 minutes, then 429.
  Unknown emails are counted too, and cost the same time (a dummy argon2 verify). Trade-off: someone
  can lock a victim's *sign-in* for 15 minutes by failing on purpose; their API keys are unaffected.
- **Recovery**: `python -m studio.admin password-link <email>` prints a set-password link. It is
  recorded in that company's own audit log (`GET /audit`, admin+), which is the only trace the
  operator leaves. Nothing in the API can do this.
- Every sign-in, logout, invite and password change is written to `tenant_audit`.

## Not done here
Email delivery, 2FA for company users, "sign out everywhere" button, per-session list in the UI.
Platform-owner sign-in is Phase 6C and reuses `sessions` (`kind = 'platform_admin'`).
