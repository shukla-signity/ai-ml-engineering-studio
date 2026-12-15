"""Model versions: every finished training run is a version of a named model.

A version is registered *from the database's own record* of a finished run (the ``done`` job plus
the experiment whose ``output_key`` is that job's output), never from what a child process said
on its way out. So a late or retried attempt can't create one, and models trained before this
phase appear too (``sync`` back-fills them).

States: ``candidate`` (passed its gate, not serving), ``production`` (serving; at most one per
name, enforced by a partial unique index), ``archived`` (was production once; stays loadable),
``rejected`` (failed its gate; can never be production).

Every change takes one advisory lock per tenant, so two requests cannot both promote.
"""

import re
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from studio.storage.keys import check_id, validate_tenant_id

NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}")
ID_RE = re.compile(r"[0-9a-f]{32}")

_COLUMNS = (
    "id, model_name, version, model_id, job_id, experiment_id, dataset_id, task_type, target, "
    "primary_metric, metrics, comparison, gate_passed, artifact_key, artifact_sha256, status, "
    "promoted_at, created_at"
)


class VersionNotFound(LookupError):
    """No such model or version for this tenant (another tenant's looks the same)."""


class VersionConflict(Exception):
    """The change is not allowed in the current state. ``code`` says why; ``forceable`` is true
    when an admin may override it with a reason."""

    def __init__(self, code: str, message: str, forceable: bool = False):
        super().__init__(message)
        self.code = code
        self.forceable = forceable


def valid_model_name(name: str) -> bool:
    return bool(NAME_RE.fullmatch(name)) and not ID_RE.fullmatch(name)


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:50].strip("-.")


def task_family(task: str | None) -> str:
    """classification | regression | forecast: what a model of this name has to stay."""
    if task in ("binary", "multiclass", "classification"):
        return "classification"
    return task or "model"


def default_model_name(spec: dict[str, Any] | None, target: str | None = None) -> str:
    """The name a model gets when the person gives none: its target and kind of task."""
    spec = spec or {}
    ref = spec.get("label_recipe") or {}
    base = spec.get("target") or target or ref.get("id") or "model"
    name = slug(f"{base}-{task_family(spec.get('task'))}")
    return name if valid_model_name(name) else "model"


def _scalars(d: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (d or {}).items() if isinstance(v, (int, float)) and v is not None}


def _view(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    for k in ("promoted_at", "created_at"):
        out[k] = out[k].isoformat() if out.get(k) else None
    return out


class ModelVersionRepo:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=False, row_factory=dict_row)

    @staticmethod
    def _lock(conn: psycopg.Connection, tenant_id: str) -> None:
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"mv:{tenant_id}",))

    # ---- registering finished runs ------------------------------------------------------

    _PENDING = """
        SELECT j.id AS job_id, j.payload, j.output_key, e.id AS experiment_id, e.dataset_id,
               e.task, e.primary_metric, e.task_spec, e.feature_config, e.test_metrics,
               e.baseline_test_metrics, e.split, e.gate_passed, e.comparison,
               o.sha256 AS artifact_sha256
        FROM jobs j
        JOIN experiments e ON e.job_id = j.id AND e.output_key = j.output_key
                          AND e.tenant_id = j.tenant_id
        JOIN objects o ON o.key = j.output_key || '/model.joblib'
        WHERE j.tenant_id = %s AND j.task_name = 'train' AND j.status = 'done'
          AND NOT EXISTS (SELECT 1 FROM model_versions mv WHERE mv.tenant_id = j.tenant_id
                          AND mv.model_id = j.payload->>'model_id')
        ORDER BY j.id
    """

    def sync(self, tenant_id: str) -> int:
        """Register every finished training run that has no version yet. Safe to call at any
        time and from any process; returns how many versions it created."""
        tenant_id = validate_tenant_id(tenant_id)
        with self._connect() as conn:
            if not conn.execute(self._PENDING + " LIMIT 1", (tenant_id,)).fetchone():
                return 0  # the usual case: nothing to do, and no lock taken
        made = 0
        with self._connect() as conn, conn.transaction():
            self._lock(conn, tenant_id)
            for row in conn.execute(self._PENDING, (tenant_id,)).fetchall():
                self._register(conn, tenant_id, row)
                made += 1
        return made

    def _register(self, conn: psycopg.Connection, tenant_id: str, r: dict[str, Any]) -> None:
        payload, spec = r["payload"], r["task_spec"] or {}
        model_id = payload["model_id"]
        target = spec.get("target") or payload.get("target")
        name = payload.get("model_name")
        if not name or not valid_model_name(name):
            name = default_model_name(spec, target)
        family = task_family(r["task"])
        first = conn.execute(
            "SELECT task_type, target FROM model_versions WHERE tenant_id = %s AND model_name = %s "
            "ORDER BY version LIMIT 1",
            (tenant_id, name),
        ).fetchone()
        if first and (task_family(first["task_type"]) != family or first["target"] != target):
            # Two runs raced for one name with different goals. Neither is lost: this one gets
            # its own name rather than joining a version history it doesn't belong to.
            name = f"{name[:55]}-{model_id[:6]}"
        version = conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 AS v FROM model_versions "
            "WHERE tenant_id = %s AND model_name = %s",
            (tenant_id, name),
        ).fetchone()["v"]
        has_production = conn.execute(
            "SELECT 1 FROM model_versions WHERE tenant_id = %s AND model_name = %s "
            "AND status = 'production'",
            (tenant_id, name),
        ).fetchone()
        if not r["gate_passed"]:
            status = "rejected"
        elif has_production:
            status = "candidate"
        else:
            status = "production"  # the first model that passes its gate has nothing to beat
        metrics = {
            "test": _scalars(r["test_metrics"]),
            "baseline": _scalars(r["baseline_test_metrics"]),
            "n_train": (r["split"] or {}).get("n_train"),
            "n_test": (r["split"] or {}).get("n_test"),
        }
        conn.execute(
            "INSERT INTO model_versions (tenant_id, model_name, version, model_id, job_id, "
            "experiment_id, dataset_id, task_type, target, primary_metric, feature_config, "
            "metrics, comparison, gate_passed, artifact_key, artifact_sha256, status, promoted_at) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,"
            "CASE WHEN %s = 'production' THEN now() END)",
            (
                tenant_id, name, version, model_id, r["job_id"], r["experiment_id"],
                r["dataset_id"], r["task"], target, r["primary_metric"],
                Jsonb(r["feature_config"]), Jsonb(metrics),
                Jsonb(r["comparison"]) if r["comparison"] else None, r["gate_passed"],
                f"{r['output_key']}/model.joblib", r["artifact_sha256"], status, status,
            ),
        )  # fmt: skip
        self._event(conn, tenant_id, name, version, "register", None, None, None, False)
        if status == "production":
            self._event(
                conn, tenant_id, name, version, "promote", None, None,
                "first version that passed its gate", False,
            )  # fmt: skip

    @staticmethod
    def _event(conn, tenant_id, name, version, action, from_version, actor, reason, forced):
        conn.execute(
            "INSERT INTO model_version_events (tenant_id, model_name, version, action, "
            "from_version, actor, reason, forced) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
            (tenant_id, name, version, action, from_version, actor, reason, forced),
        )

    # ---- reading ------------------------------------------------------------------------

    def list_models(self, tenant_id: str) -> list[dict[str, Any]]:
        """One entry per model name: what it is, what is serving, how many versions exist."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT model_name AS name, "
                "  (array_agg(task_type ORDER BY version))[1] AS task_type, "
                "  (array_agg(target ORDER BY version))[1] AS target, "
                "  COUNT(*) AS versions, MAX(version) AS latest_version, "
                "  MAX(version) FILTER (WHERE status = 'production') AS production_version, "
                "  COUNT(*) FILTER (WHERE status = 'candidate') AS candidates, "
                "  MAX(created_at) AS updated_at "
                "FROM model_versions WHERE tenant_id = %s GROUP BY model_name "
                "ORDER BY MAX(created_at) DESC, model_name",
                (validate_tenant_id(tenant_id),),
            ).fetchall()
        for r in rows:
            r["updated_at"] = r["updated_at"].isoformat()
        return rows

    def versions(self, tenant_id: str, name: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM model_versions WHERE tenant_id = %s AND model_name = %s "
                "ORDER BY version DESC",
                (validate_tenant_id(tenant_id), name),
            ).fetchall()
        return [_view(r) for r in rows]

    def get(self, tenant_id: str, name: str, version: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM model_versions WHERE tenant_id = %s AND model_name = %s "
                "AND version = %s",
                (validate_tenant_id(tenant_id), name, version),
            ).fetchone()
        return _view(row) if row else None

    def production(self, tenant_id: str, name: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM model_versions WHERE tenant_id = %s AND model_name = %s "
                "AND status = 'production'",
                (validate_tenant_id(tenant_id), name),
            ).fetchone()
        return _view(row) if row else None

    def latest(self, tenant_id: str, name: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM model_versions WHERE tenant_id = %s AND model_name = %s "
                "ORDER BY version DESC LIMIT 1",
                (validate_tenant_id(tenant_id), name),
            ).fetchone()
        return _view(row) if row else None

    def by_model_id(self, tenant_id: str, model_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM model_versions WHERE tenant_id = %s AND model_id = %s",
                (validate_tenant_id(tenant_id), check_id(model_id)),
            ).fetchone()
        return _view(row) if row else None

    def history(self, tenant_id: str, name: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT version, action, from_version, actor, reason, forced, created_at "
                "FROM model_version_events WHERE tenant_id = %s AND model_name = %s "
                "ORDER BY id DESC",
                (validate_tenant_id(tenant_id), name),
            ).fetchall()
        for r in rows:
            r["created_at"] = r["created_at"].isoformat()
        return rows

    # ---- changing what serves -----------------------------------------------------------

    def promote(
        self,
        tenant_id: str,
        name: str,
        version: int,
        *,
        actor: str,
        force: bool = False,
        reason: str | None = None,
        min_improvement: float = 0.0,
    ) -> dict[str, Any]:
        """Make a candidate the production version; the current one is archived. Allowed only
        when the candidate passed its gate and beat the production model on the same held-out
        test set. An admin can override the comparison (never the gate) with ``force`` and a
        reason, and the override is recorded."""
        tenant_id = validate_tenant_id(tenant_id)
        with self._connect() as conn, conn.transaction():
            self._lock(conn, tenant_id)
            v = self._one(conn, tenant_id, name, version)
            champion = conn.execute(
                "SELECT * FROM model_versions WHERE tenant_id = %s AND model_name = %s "
                "AND status = 'production'",
                (tenant_id, name),
            ).fetchone()
            blocker = self._blocker(v, champion, min_improvement)
            forced = False
            if blocker is not None:
                if not (force and blocker.forceable):
                    raise blocker
                if not (reason or "").strip():
                    raise VersionConflict("reason_required", "say why you are overriding this")
                forced = True
            if champion is not None:
                self._set(conn, champion["id"], "archived")
            self._set(conn, v["id"], "production", promoted=True)
            self._event(
                conn, tenant_id, name, version, "promote",
                champion["version"] if champion else None, actor, reason, forced,
            )  # fmt: skip
        return self.get(tenant_id, name, version)  # type: ignore[return-value]

    @staticmethod
    def _blocker(v, champion, min_improvement: float) -> VersionConflict | None:
        if v["status"] == "production":
            return VersionConflict("already_production", "this version is already in production")
        if v["status"] == "rejected" or not v["gate_passed"]:
            return VersionConflict(
                "gate_failed", "this version failed its promotion gate and can't be promoted"
            )
        if v["status"] == "archived":
            return VersionConflict(
                "archived", "this version was retired; use rollback to bring it back"
            )
        if champion is None:
            return None
        cmp = v["comparison"] or {}
        if (
            cmp.get("status") != "compared"
            or cmp.get("delta") is None
            or cmp.get("champion", {}).get("model_id") != (champion["model_id"])
        ):
            why = cmp.get("reason") if cmp.get("status") == "not_comparable" else None
            return VersionConflict(
                "comparison_required",
                "this version was not scored against the model that is in production now"
                + (f" ({why})" if why else "")
                + ". Retrain with the current model in place, or an admin can override it "
                "with a reason.",
                forceable=True,
            )
        if cmp["delta"] < min_improvement:
            return VersionConflict(
                "challenger_not_better",
                f"on the same test rows this version scores {cmp['challenger']['score']:.4g} "
                f"({cmp['metric']}) against {cmp['champion']['score']:.4g} for the production "
                "model, so it does not replace it",
                forceable=True,
            )
        return None

    def rollback(
        self,
        tenant_id: str,
        name: str,
        *,
        actor: str,
        to_version: int | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Put the previous production version back (or ``to_version``, which must be a retired
        one). The version being replaced is archived, so it can itself be rolled back to."""
        tenant_id = validate_tenant_id(tenant_id)
        with self._connect() as conn, conn.transaction():
            self._lock(conn, tenant_id)
            current = conn.execute(
                "SELECT * FROM model_versions WHERE tenant_id = %s AND model_name = %s "
                "AND status = 'production'",
                (tenant_id, name),
            ).fetchone()
            if current is None:
                if not self._exists(conn, tenant_id, name):
                    raise VersionNotFound(name)
                raise VersionConflict("no_production", "nothing is in production to roll back")
            if to_version is None:
                prev = conn.execute(
                    "SELECT from_version FROM model_version_events WHERE tenant_id = %s "
                    "AND model_name = %s AND version = %s AND action IN ('promote', 'rollback') "
                    "ORDER BY id DESC LIMIT 1",
                    (tenant_id, name, current["version"]),
                ).fetchone()
                to_version = prev["from_version"] if prev else None
                if to_version is None:
                    raise VersionConflict(
                        "no_previous", "there is no earlier production version to go back to"
                    )
            target = self._one(conn, tenant_id, name, to_version)
            if target["id"] == current["id"]:
                raise VersionConflict("already_production", "that version is already in production")
            if target["status"] != "archived":
                raise VersionConflict(
                    "not_archived",
                    f"version {to_version} was never in production ({target['status']}); "
                    "promote it instead",
                )
            self._set(conn, current["id"], "archived")
            self._set(conn, target["id"], "production", promoted=True)
            self._event(
                conn, tenant_id, name, to_version, "rollback", current["version"], actor,
                reason, False,
            )  # fmt: skip
        return self.get(tenant_id, name, to_version)  # type: ignore[return-value]

    @staticmethod
    def _exists(conn, tenant_id: str, name: str) -> bool:
        return (
            conn.execute(
                "SELECT 1 FROM model_versions WHERE tenant_id = %s AND model_name = %s LIMIT 1",
                (tenant_id, name),
            ).fetchone()
            is not None
        )

    @staticmethod
    def _one(conn, tenant_id: str, name: str, version: int) -> dict[str, Any]:
        row = conn.execute(
            "SELECT * FROM model_versions WHERE tenant_id = %s AND model_name = %s "
            "AND version = %s",
            (tenant_id, name, version),
        ).fetchone()
        if row is None:
            raise VersionNotFound(f"{name} v{version}")
        return row

    @staticmethod
    def _set(conn, row_id: int, status: str, promoted: bool = False) -> None:
        conn.execute(
            "UPDATE model_versions SET status = %s"
            + (", promoted_at = now()" if promoted else "")
            + " WHERE id = %s",
            (status, row_id),
        )
