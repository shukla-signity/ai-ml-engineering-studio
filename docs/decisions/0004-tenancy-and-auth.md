# 0004: Multi-tenancy, API keys and per-tenant job limits (Phase 4)

## Model
`tenants` (id slug, name, job limits) -> `users` (email, role: owner > admin > member)
-> `api_keys`. A key belongs to a user and carries that user's tenant; a composite foreign
key `(user_id, tenant_id) -> users(id, tenant_id)` makes a cross-tenant key impossible
at the database level (tested). `datasets`, `objects` and `jobs` now reference `tenants`.

## Authentication
`Authorization: Bearer studio_<key id>_<secret>`. The id (32 hex) is a lookup handle; the
secret is 256 random bits. Only `sha256(secret)` is stored, compared in constant time.
A fast hash is correct here: the secret cannot be guessed, so a slow password hash adds
cost and no security. Missing, malformed, wrong, revoked, expired and disabled-user keys
all give the same 401. Removing a user revokes every key they have. `last_used_at` is
written at most once a minute so reads don't turn into writes.

## The tenant is never client-supplied
It comes only from the authenticated key. Headers, query strings and bodies cannot name
a tenant (tested). A resource of another tenant gives the same status and body as one that
doesn't exist (404), so ids can't be probed. `test_every_route_is_covered` fails if an
endpoint is added without being put through the cross-tenant checks.

## Roles
Members use their workspace (upload, train, predict, manage their own keys). Admins also
manage users and see all keys. Nobody can grant or remove a role above their own, or
remove themselves. There is deliberately **no platform-wide admin API**: tenants are made
by the operator with `python -m studio.admin create-tenant`, so there is no super-key to
steal. Phase 5G (LLM credentials) will require the admin role.

## Per-tenant job limits (fairness)
`tenants.max_concurrent_jobs` limits a tenant's *running* jobs. `Queue.claim` skips
tenants at their limit, so one tenant's backlog can't hold every worker. A plain
count-then-claim would let two workers both take the last slot, so for a limited tenant the
claim locks the tenant row (`FOR NO KEY UPDATE`), recounts, and retries if it lost the
race (tested with 10 concurrent claimers: never over the limit, never a duplicate).
`max_queued_jobs` caps queued + running per tenant at the API (HTTP 429), so a tenant
cannot grow the queue without bound. Tenants created by the migration have NULL (no
limits), so existing behaviour is unchanged; new tenants get the `STUDIO_TENANT_MAX_*`
defaults. Retries, cancels and the sweeper release a slot like any other stop.

## Jobs
`jobs.tenant_id` is the source of truth for ownership (the migration backfills it from old
payloads). The worker and child process read it from the column, so a payload can't claim
another tenant's storage prefix (tested).

## Known limits / next
- No rate limiting of requests or failed logins (keys are unguessable; limiting is Phase 8).
- No self-service signup or key recovery: a lost key is replaced by an admin.
- Keys travel in a header: serve over HTTPS in any real deployment.
- Per-tenant storage quotas are not enforced yet.
