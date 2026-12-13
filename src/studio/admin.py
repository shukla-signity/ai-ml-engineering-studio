"""Operator CLI. Creating a tenant is an operator action, not an API call, so there is no
platform-wide admin role for an attacker to steal.

    python -m studio.admin create-tenant acme --email owner@acme.com [--name "Acme Ltd"]
    python -m studio.admin set-limits acme --max-concurrent 4 --max-queued 100

The owner's API key is printed once. It is not recoverable: if it is lost, the owner
(or any admin of that tenant) issues a new one.
"""

import argparse
import sys

import psycopg

from studio import db
from studio.auth import AuthError, AuthRepo
from studio.config import get_settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="studio.admin")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create-tenant", help="create a tenant with its first owner and API key")
    c.add_argument("tenant_id")
    c.add_argument("--email", required=True, help="the owner's email")
    c.add_argument("--name", default="")
    c.add_argument("--max-concurrent", type=int, help="jobs running at once (default: settings)")
    c.add_argument("--max-queued", type=int, help="jobs queued + running (default: settings)")

    lim = sub.add_parser("set-limits", help="change a tenant's job limits")
    lim.add_argument("tenant_id")
    lim.add_argument("--max-concurrent", type=int)
    lim.add_argument("--max-queued", type=int)

    args = ap.parse_args(argv)
    settings = get_settings()
    db.upgrade(settings.database_url)
    repo = AuthRepo(settings.database_url)
    try:
        if args.cmd == "create-tenant":
            user, key = repo.create_tenant(
                args.tenant_id,
                args.name or args.tenant_id,
                args.email,
                args.max_concurrent or settings.tenant_max_concurrent_jobs,
                args.max_queued or settings.tenant_max_queued_jobs,
            )
            print(f"created tenant '{args.tenant_id}' with owner {user['email']}")
            print(f"API key (shown once, store it safely):\n  {key.plaintext}")
        else:
            with psycopg.connect(settings.database_url, autocommit=True) as conn:
                n = conn.execute(
                    "UPDATE tenants SET "
                    "max_concurrent_jobs = COALESCE(%s, max_concurrent_jobs), "
                    "max_queued_jobs = COALESCE(%s, max_queued_jobs) WHERE id = %s",
                    (args.max_concurrent, args.max_queued, args.tenant_id),
                ).rowcount
            if n == 0:
                raise AuthError(f"no tenant '{args.tenant_id}'")
            print("limits updated")
    except (AuthError, psycopg.errors.CheckViolation) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
