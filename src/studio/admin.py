"""Operator CLI. Creating a tenant is an operator action, not an API call.

    python -m studio.admin migrate                # bring the database up to date (compose runs it)
    python -m studio.admin create-tenant acme --email owner@acme.com [--name "Acme Ltd"]
    python -m studio.admin set-limits acme --max-concurrent 4 --max-queued 100
    python -m studio.admin password-link owner@acme.com   # set-password link, for a locked-out user
    python -m studio.admin create-platform-admin me@example.com   # link to set up the owner login
    python -m studio.admin new-secrets-key        # print a master key for STUDIO_SECRETS_KEY
    python -m studio.admin setup-secrets          # create that key in .env if there is none
    python -m studio.admin reencrypt-secrets      # after rotating that key (see ADR 0009)

The owner's API key is printed once. It is not recoverable: if it is lost, the owner
(or any admin of that tenant) issues a new one.
"""

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

import psycopg

from studio import db
from studio.auth import AuthError, AuthRepo
from studio.config import get_settings
from studio.llm.config import LLMConfigManager, SecretsNotConfigured
from studio.llm.crypto import SecretsError, generate_master_key
from studio.login import LoginRepo
from studio.platform import PlatformRepo

_KEY_LINE = re.compile(r"^\s*STUDIO_SECRETS_KEY\s*=\s*(.*?)\s*$")


def setup_secrets(env_path: Path) -> str:
    """Make sure ``env_path`` holds a master key. Returns ``"set_in_environment"`` (it is already
    set in the process environment), ``"exists"`` (already in the file), ``"filled"`` (an empty
    ``STUDIO_SECRETS_KEY=`` line was filled in) or ``"created"`` (a line was added). A key that
    is already there is never replaced: that would make every stored provider key unreadable.
    The key itself is never returned or printed."""
    if os.environ.get("STUDIO_SECRETS_KEY", "").strip():
        return "set_in_environment"
    lines = env_path.read_text().splitlines(keepends=True) if env_path.exists() else []
    found = [(i, _KEY_LINE.match(line)) for i, line in enumerate(lines)]
    found = [(i, m) for i, m in found if m]
    if any(m.group(1).strip("\"'") for _, m in found):
        return "exists"
    new_line = f"STUDIO_SECRETS_KEY={generate_master_key()}\n"
    if found:
        lines[found[0][0]] = new_line
        outcome = "filled"
    else:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.append(new_line)
        outcome = "created"
    mode = env_path.stat().st_mode & 0o777 if env_path.exists() else 0o600
    fd, tmp = tempfile.mkstemp(dir=env_path.parent or ".", prefix=".env.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("".join(lines))
        os.chmod(tmp, mode)
        os.replace(tmp, env_path)
    except BaseException:
        os.unlink(tmp)
        raise
    return outcome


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

    pl = sub.add_parser(
        "password-link",
        help="print a one-time set-password link for an existing user (logged in their audit log)",
    )
    pl.add_argument("email")

    sub.add_parser("migrate", help="apply database migrations and exit")

    cpa = sub.add_parser(
        "create-platform-admin",
        help="print a one-time link that sets up (or resets) a platform owner's sign-in",
    )
    cpa.add_argument("email")

    sub.add_parser("new-secrets-key", help="print a new master key for encrypting AI provider keys")
    ss = sub.add_parser(
        "setup-secrets", help="create the master key for AI provider keys in .env if missing"
    )
    ss.add_argument("--env-file", default=".env", help="the file to write (default: .env)")
    sub.add_parser(
        "reencrypt-secrets", help="re-encrypt stored AI provider keys with the current master key"
    )

    args = ap.parse_args(argv)
    if args.cmd == "new-secrets-key":
        print(generate_master_key())
        return 0
    if args.cmd == "setup-secrets":
        outcome = setup_secrets(Path(args.env_file))
        print(
            {
                "created": f"created a new encryption key in {args.env_file}.",
                "filled": f"created a new encryption key in {args.env_file}.",
                "exists": f"{args.env_file} already has an encryption key; left unchanged.",
                "set_in_environment": "STUDIO_SECRETS_KEY is already set in the environment; "
                "left unchanged.",
            }[outcome]
        )
        if outcome in ("created", "filled"):
            print("Restart the API so it picks the key up, then open Settings: AI provider.")
            print("Keep a backup of the key: without it, saved provider keys cannot be read.")
        return 0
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
        elif args.cmd == "password-link":
            logins = LoginRepo(settings.database_url, settings)
            _, token = logins.password_link_for(args.email)
            print(f"set-password link for {args.email} (valid {settings.invite_days:g} days):")
            print(f"  {logins.link(token)}")
        elif args.cmd == "migrate":
            print("database is up to date")
        elif args.cmd == "create-platform-admin":
            logins = LoginRepo(settings.database_url, settings)
            llm = LLMConfigManager(settings.database_url, settings)
            platform = PlatformRepo(settings.database_url, settings, llm, logins)
            _, token = platform.create_admin_link(args.email)
            print(
                f"setup link for platform owner {args.email} (valid {settings.invite_days:g} days):"
            )
            print(f"  {platform.setup_link(token)}")
            print("Open it, choose a password and scan the code with an authenticator app.")
        elif args.cmd == "reencrypt-secrets":
            changed = LLMConfigManager(settings.database_url, settings).reencrypt_all()
            version = settings.secrets_key_version
            print(f"re-encrypted {changed} credential(s) with key version {version}")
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
    except (AuthError, SecretsError, SecretsNotConfigured, psycopg.errors.CheckViolation) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
