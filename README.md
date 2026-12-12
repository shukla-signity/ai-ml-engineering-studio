# AI/ML Engineering Studio

A multi-tenant ML platform: upload tabular data, train models as background jobs,
store signed model artifacts, and serve predictions from a hardened inference service.
Built as a learning project, phase by phase.

> Status: Phase 1 (thin end-to-end slice: upload CSV, train, predict). See `docs/architecture-spikes-report.md` for the
> evidence behind the architecture decisions.

## Quick start

```bash
cp .env.example .env            # edit passwords
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
docker compose up -d            # Postgres (add --profile tools for pgAdmin on :5050)
pytest
```

## Run the Phase 1 demo

```bash
pip install -e ".[dev,ui]"
uvicorn studio.api.main:create_app --factory --port 8000     # API, docs at /docs
streamlit run src/studio/ui/app.py                            # UI on :8501
```

Upload a CSV, pick the target column and problem type, train, then predict.

## Layout

- `src/studio/` application code (`api`, `worker`, `storage`, `signer`, `inference`)
- `tests/` automated tests
- `spikes/` throwaway experiments that validated the architecture
- `docs/` reports and decision log

## Branching

`main` (stable, tagged) <- `develop` <- `feature/phase-N-name`. PRs only, CI must pass.
