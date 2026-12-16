# Web app

Next.js (App Router, TypeScript, Tailwind) for companies (`/app/*`) and the platform owner
(`/platform/*`). It only talks to the FastAPI backend through `/api` on its own origin, with a
cookie session and a CSRF header (see `src/lib/api.ts`). Auth and roles are enforced by the API;
the UI only hides what a role can't use.

```bash
# needs Node 22+ (e.g. via nvm)
cd web && npm ci
API_URL=http://localhost:8000 npm run dev      # /api/* is rewritten to the API
npm run lint && npx tsc --noEmit && npm run build
```

`API_URL` is read when `next dev`/`next build` starts, not at run time. With Docker, Caddy sends
`/api` to the API, so the app is served on one origin: `docker compose --profile app up --build`
and open http://localhost:8080 (set `STUDIO_COOKIE_SECURE=false` in `.env` for plain http).

## Tests

```bash
npm test          # Vitest: helpers and components
npm run e2e       # Playwright against a throwaway stack (see e2e/stack.sh); needs the dev
                  # Postgres up, the Python venv, and `npx playwright install chromium`
```
