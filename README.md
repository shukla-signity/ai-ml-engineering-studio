# AI/ML Engineering Studio

A multi-tenant ML platform: upload tabular data, train models as background jobs,
store signed model artifacts, and serve predictions from a hardened inference service.
Built as a learning project, phase by phase.

> Status: Phase 0 (foundation). See `docs/architecture-spikes-report.md` for the
> evidence behind the architecture decisions.

## Quick start

```bash
cp .env.example .env            # edit passwords
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
docker compose up -d            # Postgres (add --profile tools for pgAdmin on :5050)
pytest
```

## Layout

- `src/studio/` application code (`api`, `worker`, `storage`, `signer`, `inference`)
- `tests/` automated tests
- `spikes/` throwaway experiments that validated the architecture
- `docs/` reports and decision log

## Branching

`main` (stable, tagged) <- `develop` <- `feature/phase-N-name`. PRs only, CI must pass.
