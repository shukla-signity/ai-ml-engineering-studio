"""prediction_intents (Phase 5H)

Revision ID: 0007
Revises: 0006

One row per "describe what you want to predict" conversation. ``turns`` keeps the whole
exchange (the request, each proposal the model made, the questions and the person's answers)
so any confirmed task can be traced back. ``task_spec`` is set only on confirmation and never
changes afterwards: reproducibility is guaranteed at the confirmed spec, not at the model's
wording. Raw model output is stored (it holds only what we sent plus the model's text, never
a key) for debugging.
"""

from alembic import op

revision = "0007"
down_revision = "0006"

UP = [
    """
    CREATE TABLE prediction_intents (
        id             TEXT PRIMARY KEY CHECK (id ~ '^[0-9a-f]{32}$'),
        tenant_id      TEXT NOT NULL REFERENCES tenants (id),
        dataset_id     TEXT NOT NULL REFERENCES datasets (id),
        status         TEXT NOT NULL CHECK (status IN (
                           'interpreting', 'needs_clarification', 'proposed', 'unsupported',
                           'confirmed', 'failed', 'cancelled')),
        turns          JSONB NOT NULL DEFAULT '[]',
        proposal       JSONB,
        validation     JSONB NOT NULL DEFAULT '[]',
        questions      JSONB NOT NULL DEFAULT '[]',
        card           JSONB,
        reason         TEXT,
        task_spec      JSONB,
        provider       TEXT,
        model          TEXT,
        prompt_version TEXT,
        fallback_used  BOOLEAN NOT NULL DEFAULT false,
        rounds         INTEGER NOT NULL DEFAULT 0,
        job_id         BIGINT,
        error          JSONB,
        created_by     TEXT NOT NULL,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
        confirmed_at   TIMESTAMPTZ,
        confirmed_by   TEXT,
        -- a task spec exists exactly when the person confirmed it
        CHECK ((status = 'confirmed') = (task_spec IS NOT NULL))
    )
    """,
    "CREATE INDEX prediction_intents_tenant_idx ON prediction_intents (tenant_id, created_at DESC)",
    "CREATE INDEX prediction_intents_dataset_idx ON prediction_intents (tenant_id, dataset_id)",
]


def upgrade() -> None:
    for stmt in UP:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP TABLE prediction_intents")
