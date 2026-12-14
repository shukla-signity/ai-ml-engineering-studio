"""Storage for prediction intents. Every statement is scoped by tenant, so another tenant's
intent id behaves exactly like one that does not exist. Every state change is a compare-and-set
on the status (and, for a model round, the round number), so two clicks, a retried job or a
late job can never apply twice or overwrite a newer state."""

from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from studio.storage.keys import check_id, new_id, validate_tenant_id

# States a person may leave by answering, changing, cancelling or retrying.
OPEN = ("interpreting", "needs_clarification", "proposed", "unsupported", "failed")
TERMINAL = ("confirmed", "cancelled")


class IntentRepo:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    def create(self, tenant_id: str, dataset_id: str, text: str, created_by: str) -> dict[str, Any]:
        """A new intent whose first model round is about to be queued (round 1)."""
        turns = [{"type": "request", "text": text}]
        with self._connect() as conn:
            return conn.execute(
                "INSERT INTO prediction_intents (id, tenant_id, dataset_id, status, turns, "
                "rounds, created_by) VALUES (%s, %s, %s, 'interpreting', %s, 1, %s) RETURNING *",
                (
                    new_id(),
                    validate_tenant_id(tenant_id),
                    check_id(dataset_id),
                    Jsonb(turns),
                    created_by,
                ),
            ).fetchone()

    def get(self, tenant_id: str, intent_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM prediction_intents WHERE tenant_id = %s AND id = %s",
                (validate_tenant_id(tenant_id), check_id(intent_id)),
            ).fetchone()

    def set_job(self, tenant_id: str, intent_id: str, round_: int, job_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                # no status condition: a fast worker may already have finished this round
                "UPDATE prediction_intents SET job_id = %s WHERE tenant_id = %s AND id = %s "
                "AND rounds = %s",
                (job_id, tenant_id, intent_id, round_),
            )

    def start_round(
        self,
        tenant_id: str,
        intent_id: str,
        allowed: tuple[str, ...],
        turn: dict[str, Any] | None,
        *,
        expected_round: int | None = None,
        bump: bool = True,
    ) -> dict[str, Any] | None:
        """Move to ``interpreting`` for another model call, adding the person's ``turn`` (their
        answers) if there is one. Only from one of the ``allowed`` states and, when given, only
        if it is still at ``expected_round`` (a stale request cannot act on a newer round);
        ``bump=False`` re-runs the same round (a retry after a failure). Returns the new row,
        or None when someone else got there first."""
        with self._connect() as conn:
            return conn.execute(
                "UPDATE prediction_intents SET status = 'interpreting', "
                "rounds = rounds + %s, job_id = NULL, "
                "turns = turns || %s::jsonb, error = NULL, reason = NULL, questions = '[]', "
                "card = NULL, updated_at = now() "
                "WHERE tenant_id = %s AND id = %s AND status = ANY(%s) "
                "AND (%s::int IS NULL OR rounds = %s) RETURNING *",
                (
                    1 if bump else 0,
                    Jsonb([turn] if turn else []),
                    tenant_id,
                    intent_id,
                    list(allowed),
                    expected_round,
                    expected_round,
                ),
            ).fetchone()

    def finish_round(
        self,
        tenant_id: str,
        intent_id: str,
        round_: int,
        *,
        status: str,
        turn: dict[str, Any],
        proposal: dict[str, Any] | None,
        validation: list[dict[str, Any]],
        questions: list[dict[str, Any]],
        card: dict[str, Any] | None,
        reason: str | None,
        provider: str | None,
        model: str | None,
        prompt_version: str | None,
        fallback_used: bool,
    ) -> bool:
        """Record the model's answer for ``round_``. False (and nothing written) if the intent
        has moved on: cancelled, or already past this round."""
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE prediction_intents SET status = %s, turns = turns || %s::jsonb, "
                "proposal = %s, validation = %s, questions = %s, card = %s, reason = %s, "
                "provider = %s, model = %s, prompt_version = %s, fallback_used = %s, "
                "error = NULL, updated_at = now() "
                "WHERE tenant_id = %s AND id = %s AND status = 'interpreting' AND rounds = %s "
                "RETURNING id",
                (
                    status, Jsonb([turn]), Jsonb(proposal) if proposal else None,
                    Jsonb(validation), Jsonb(questions), Jsonb(card) if card else None,
                    reason, provider, model, prompt_version, fallback_used,
                    tenant_id, intent_id, round_,
                ),
            ).fetchone()  # fmt: skip
            return row is not None

    def fail(
        self, tenant_id: str, intent_id: str, round_: int | None, code: str, message: str
    ) -> bool:
        """The round could not finish (provider down, key rejected ...). ``round_`` None means
        any round (used when reconciling with a job that died)."""
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE prediction_intents SET status = 'failed', error = %s, updated_at = now() "
                "WHERE tenant_id = %s AND id = %s AND status = 'interpreting' "
                "AND (%s::int IS NULL OR rounds = %s) RETURNING id",
                (Jsonb({"code": code, "message": message}), tenant_id, intent_id, round_, round_),
            ).fetchone()
            return row is not None

    def confirm(
        self, tenant_id: str, intent_id: str, task_spec: dict[str, Any], confirmed_by: str
    ) -> dict[str, Any] | None:
        """Freeze the spec. Only a ``proposed`` intent can be confirmed, and only once."""
        with self._connect() as conn:
            return conn.execute(
                "UPDATE prediction_intents SET status = 'confirmed', task_spec = %s, "
                "confirmed_at = now(), confirmed_by = %s, updated_at = now() "
                "WHERE tenant_id = %s AND id = %s AND status = 'proposed' RETURNING *",
                (Jsonb(task_spec), confirmed_by, tenant_id, intent_id),
            ).fetchone()

    def cancel(self, tenant_id: str, intent_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            return conn.execute(
                "UPDATE prediction_intents SET status = 'cancelled', updated_at = now() "
                "WHERE tenant_id = %s AND id = %s AND status = ANY(%s) RETURNING *",
                (tenant_id, intent_id, list(OPEN)),
            ).fetchone()
