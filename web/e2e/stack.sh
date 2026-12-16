#!/usr/bin/env bash
# Starts a throwaway copy of the whole app for the browser tests: a fresh Postgres database
# (studio_e2e on the dev server), the API, a worker, and the built web app on :3100.
# Playwright runs this as its webServer and stops it (and everything it started) afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(cd .. && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
BASE_URL="${STUDIO_DATABASE_URL:-$(grep -E '^STUDIO_DATABASE_URL=' "$ROOT/.env" | cut -d= -f2-)}"
export E2E_DB="${BASE_URL%/*}/studio_e2e"
"$PY" - <<PY
import os, psycopg
base = os.environ["E2E_DB"].rsplit("/", 1)[0] + "/postgres"
with psycopg.connect(base, autocommit=True) as c:
    c.execute("DROP DATABASE IF EXISTS studio_e2e WITH (FORCE)")
    c.execute("CREATE DATABASE studio_e2e")
PY
export STUDIO_DATABASE_URL="$E2E_DB"
export STUDIO_COOKIE_SECURE=false
export STUDIO_STORAGE_DIR="$(mktemp -d)"
export STUDIO_QUALITY_ON_UPLOAD=true
cd "$ROOT"
"$PY" -m studio.admin migrate
"$PY" -m studio.admin create-tenant e2e --email owner@e2e.test --name "E2E Co"
"$PY" -m uvicorn studio.api.main:create_app --factory --port 8100 --log-level warning &
API=$!
"$PY" -m studio.worker &
WORKER=$!
trap 'kill $API $WORKER 2>/dev/null || true' EXIT
cd web
API_URL=http://localhost:8100 npm run build
exec npx next start -p 3100
