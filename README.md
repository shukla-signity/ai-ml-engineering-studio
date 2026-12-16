# AI/ML Engineering Studio

A multi-tenant ML platform: upload tabular data, train models as background jobs,
store signed model artifacts, and serve predictions from a hardened inference service.
Built as a learning project, phase by phase.

> Status: Phase 5E (uncertainty, explanations, model card, monitoring), 5D (model versions, promotion, rollback, retraining), 5H (describe your goal in words) and 5G (AI provider settings) on top of 5A-5C (quality report, task specs and
> features, AutoML with experiment tracking) and Phase 4 (API-key auth, tenants and roles,
> per-tenant job limits). See `docs/architecture-spikes-report.md` for the evidence
> behind the architecture decisions.

## Quick start

```bash
cp .env.example .env            # edit passwords
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
docker compose up -d            # Postgres (add --profile tools for pgAdmin on :5050)
pytest
```

## Run the demo

```bash
pip install -e ".[dev]"
docker compose up -d --wait                                   # Postgres
python -m studio.admin create-tenant acme --email you@example.com   # migrates, prints your API key once
uvicorn studio.api.main:create_app --factory --port 8000      # API, docs at /docs
python -m studio.worker                                       # worker (run several if you like)
(cd web && npm ci && API_URL=http://localhost:8000 npm run dev)    # web app on :3000, see web/README.md
```

Every endpoint except `/health` needs `Authorization: Bearer <api key>`. The key decides
the tenant; one tenant can never see another's datasets, jobs or models (they get 404).
Owners and admins add users with `POST /users`; `python -m studio.admin set-limits` changes
a tenant's job limits. Details: `docs/decisions/0004-tenancy-and-auth.md`.

Upload a CSV, pick the target column and problem type, train (a worker picks the job
up; the UI shows progress), then predict. Try `kill -9` on the worker mid-training and
start another: the job is recovered and finishes once.

## Dataset quality report

Every upload queues a background `quality` job. `POST /datasets/{id}/analyze` with
`{"target": "...", "task": "classification|regression"}` builds a report for that goal, and
`GET /datasets/{id}/report[?target=&task=]` returns it (202 while pending). Each check is
`pass | warn | fail` with the measured value, the threshold and a plain-language reason;
there is no opaque score. Columns that would hurt training (constant, identifier-like,
nearly empty, leaking the target) are listed in `excluded_columns`. Details:
`docs/decisions/0005-dataset-quality-report.md`.

## AI provider (optional)

Admins can connect an AI provider (Anthropic Claude, OpenAI, Google Gemini, xAI Grok, Mistral,
Groq, DeepSeek, Together AI, OpenRouter or a local Ollama) in the UI under *Settings: AI
provider*, or through `/llm/...`. Anything else is usually reachable through OpenRouter. Each
workspace brings its own key; keys are encrypted at rest with `STUDIO_SECRETS_KEY`. The first
time, run `python -m studio.admin setup-secrets` (it writes the key into `.env` and never
replaces an existing one), restart the API, and open Settings. Keys are never shown again, only
their last four characters. The provider will only ever see column names and summary statistics,
never rows, and only proposes; AutoML still picks the model and you confirm. Details:
`docs/decisions/0008-llm-provider-layer.md`, `0009-credential-encryption.md`.

## Describe your goal (optional)

With an AI provider configured, the *Describe your goal* page (or `POST /datasets/{id}/intents`)
turns a sentence such as "which customers will stop buying in the next 30 days" into a task. The
platform asks you to confirm anything it cannot know (what counts as "stopped buying"), checks
every column and setting against your data, shows what it understood, and trains only after you
confirm. Invented columns, unsupported requests and data that failed the quality report are
refused with a reason, never guessed. The AI never picks the model and never sees a row.
Details: `docs/decisions/0010-intent-engine.md`.

## Model versions and retraining

Every finished training run is a *version* of a named model (`model_name` on `POST /models/train`,
default `<target>-<kind>`). One version serves (`production`); a new one starts as a `candidate`,
is scored against the production model on its own held-out test rows, and replaces it only through
`POST /models/{name}/versions/{v}/promote` (admins; a failed gate can never be promoted; an
overridden comparison needs a reason). `POST /models/{name}/rollback` puts the previous version
back, and the old one stays loadable. Predict with a model id or just the name (= the production
version). Add rows with `POST /datasets/{id}/append` (same columns and types, duplicates dropped
and counted, a new dataset version that points at the old one), ask `GET
/models/{name}/retrain-check` whether the new data justifies it, and `POST /models/{name}/retrain`
trains the next version. Details and limits: `docs/decisions/0011-model-versions-and-retraining.md`.

## Trusting a prediction, and watching it

`POST /models/{name-or-id}/predict` returns, next to each prediction: calibrated class
probabilities (classification) or a 90% interval (regression; per step for forecasts), the
`warnings` for inputs the model was not trained for (a value outside the training range, an
unseen category, text in a number column, a missing input), and with `"explain": true` the
columns that pushed that row up or down. `GET /models/{ref}/card` is the model card: important
columns, the gain over the baseline, whether more data would help, weak groups, limitations.
Every served row is logged (`prediction_id`); report what really happened with `POST
/models/{ref}/actuals`. A monitor job (every `STUDIO_MONITOR_INTERVAL_S` in the worker, or `POST
/models/{ref}/monitor`) compares live inputs and outputs with the training data, measures live
error from the actuals, and keeps `GET /models/{ref}/alerts` up to date. Drift feeds
`retrain-check`; an alert never retrains or promotes anything. Details and limits:
`docs/decisions/0012-uncertainty-explanations-monitoring.md`.

## The web app

`web/` is a Next.js app with one screen per question a business owner asks. It only talks to
the API (never the database), so it shows exactly what the API enforces: your role, your tenant.

| Screen | Answers |
|---|---|
| Datasets, quality report | Is this data good enough, and what will the platform do about the problems? |
| Describe your goal | Say in words what to predict; check what was understood; confirm before anything trains. |
| Train | Pick a column and kind of answer, watch progress. |
| Model: Performance | How much better than a trivial guess? Did it memorise? How far to trust its probabilities or ranges? Where is it weak? |
| Model: Experiments | Which algorithms were tried, how each scored on unseen data, did the winner pass the promotion checks? |
| Model: Versions | Which version serves? Promote, roll back (admins), retrain check, history. |
| Model: Monitoring, Monitoring | Is live data drifting? Open alerts across all models. |
| Predict | One case or a CSV, with chances or a range, what drove the answer, and a way to report what really happened. |
| Settings | People and invites, API keys, AI provider, password. |
| Platform owner console | Companies, counts-only usage, platform AI provider, audit log. |

Text that comes from your data or the AI is always shown as plain text. Members can look at
everything but cannot promote, roll back or acknowledge alerts. Nothing is retrained or
replaced automatically. Tests: `cd web && npm test` (Vitest) and `npm run e2e` (Playwright
against a throwaway stack, see `web/e2e/stack.sh`). Design notes:
`docs/decisions/0013-dashboard.md`, `docs/superpowers/specs/`.

## How jobs work

`POST /models/train` returns `202` with a `job_id`. A worker claims the job with
`SELECT ... FOR UPDATE SKIP LOCKED`, runs training in a **child process**, and keeps a
heartbeat. If the worker dies, a sweeper requeues the job. Completion is compare-and-set
on the attempt number, and each attempt writes to its own folder, so a slow or retried
attempt can never overwrite the winner. Poll `GET /jobs/{id}`; cancel with
`POST /jobs/{id}/cancel`.

## Storage and datasets

All files are objects under `tenants/<tenant>/...`, written atomically through a
`StorageBackend` interface (local disk today; the in-memory backend passes the same
contract tests, and Garage/S3 would slot in). Every object's SHA-256 is recorded in
Postgres and **verified on every read**, so a modified model or dataset file is refused
before it is loaded. Uploaded CSVs are validated strictly, converted to Parquet with
Polars, and profiled (types, nulls, uniques, data-quality warnings).
Details: `docs/decisions/0003-storage-and-datasets.md`.

## Layout

- `src/studio/` application code (`api`, `worker`, `storage`, `quality`, `datasets.py`, `append.py`, `versions.py`, `monitoring.py`, `ml`, `llm`, `intent`; `signer` and `inference` come later)
- `web/` the Next.js web app (company dashboard and platform owner console), with Vitest and Playwright tests
- `tests/` automated tests
- `spikes/` throwaway experiments that validated the architecture
- `docs/` reports and decision log

## Branching

`main` (stable, tagged) <- `develop` <- `feature/phase-N-name`. PRs only, CI must pass.
