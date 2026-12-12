# AI/ML Engineering Studio

A multi-tenant ML platform: upload tabular data, train models as background jobs,
store signed model artifacts, and serve predictions from a hardened inference service.
Built as a learning project, phase by phase.

> Status: Phase 2 (training runs as background jobs on a Postgres queue). See `docs/architecture-spikes-report.md` for the
> evidence behind the architecture decisions.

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
pip install -e ".[dev,ui]"
docker compose up -d --wait                                   # Postgres
python -c "from studio import db; from studio.config import get_settings; db.upgrade(get_settings().database_url)"
uvicorn studio.api.main:create_app --factory --port 8000      # API, docs at /docs
python -m studio.worker                                       # worker (run several if you like)
streamlit run src/studio/ui/app.py                            # UI on :8501
```

Upload a CSV, pick the target column and problem type, train (a worker picks the job
up; the UI shows progress), then predict. Try `kill -9` on the worker mid-training and
start another: the job is recovered and finishes once.

## How jobs work

`POST /models/train` returns `202` with a `job_id`. A worker claims the job with
`SELECT ... FOR UPDATE SKIP LOCKED`, runs training in a **child process**, and keeps a
heartbeat. If the worker dies, a sweeper requeues the job. Completion is compare-and-set
on the attempt number, and each attempt writes to its own folder, so a slow or retried
attempt can never overwrite the winner. Poll `GET /jobs/{id}`; cancel with
`POST /jobs/{id}/cancel`.

## Layout

- `src/studio/` application code (`api`, `worker`, `storage`, `signer`, `inference`)
- `tests/` automated tests
- `spikes/` throwaway experiments that validated the architecture
- `docs/` reports and decision log

## Branching

`main` (stable, tagged) <- `develop` <- `feature/phase-N-name`. PRs only, CI must pass.
