"""Task handlers. They run inside the child process, never inside the worker.

Each handler gets the job payload and a TaskContext, and writes everything it
produces into ctx.out_dir (attempt-scoped). It does not decide whether the
result "counts": the worker does that with a compare-and-set in the database.
"""

import io
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import joblib

from studio.config import get_settings
from studio.datasets import DatasetRepo, read_dataset, read_dataset_frame
from studio.experiments import ExperimentRepo
from studio.intent.engine import PROMPT_VERSION, interpret, quality_blockers
from studio.intent.repo import IntentRepo
from studio.llm.base import LLMError
from studio.llm.config import LLMConfigManager, LLMCredentialInvalid, LLMNotConfigured
from studio.llm.crypto import SecretsError
from studio.llm.service import LLMService
from studio.ml.automl import run_experiment
from studio.ml.automl.run import spec_from_legacy
from studio.ml.compare import compare_to_champion
from studio.ml.monitor import Thresholds, analyze
from studio.ml.taskspec import TaskSpec
from studio.ml.train import TrainingError
from studio.monitoring import MonitoringRepo
from studio.quality import build_report
from studio.storage.base import IntegrityError, ObjectNotFound, StoredObject
from studio.storage.objects import ObjectStore
from studio.versions import ModelVersionRepo
from studio.worker.queue import Queue


class PermanentTaskError(Exception):
    """Retrying would give the same result (bad input). The job fails immediately."""


def job_tenant(job: dict[str, Any]) -> str:
    """The tenant that owns a job: the jobs.tenant_id column, the single source of truth."""
    return job["tenant_id"]


@dataclass
class TaskContext:
    queue: Queue
    store: ObjectStore
    datasets: DatasetRepo
    job_id: int
    attempt: int
    tenant_id: str
    prefix: str  # attempt-scoped storage prefix; everything a task writes goes below it
    llm_transport: Any = None  # tests replace the network used to reach AI providers

    def progress(self, percent: int, message: str) -> None:
        self.queue.set_progress(self.job_id, self.attempt, percent, message)

    def save(self, name: str, data: bytes) -> StoredObject:
        return self.store.put(f"{self.prefix}/{name}", data)


def _json_default(v: Any) -> Any:
    if hasattr(v, "item"):  # numpy scalars
        return v.item()
    if hasattr(v, "tolist"):
        return v.tolist()
    raise TypeError(f"cannot store {type(v).__name__}")


def _finite(obj: Any) -> Any:
    """The same value with NaN and Infinity replaced by None, numpy values unwrapped."""
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        return _finite(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def dumps_json(obj: Any) -> bytes:
    """Strict JSON for stored files. ``json.dumps`` writes NaN/Infinity, which is not JSON:
    other readers (and our own API's response encoder) reject it."""
    return json.dumps(_finite(obj), default=_json_default, allow_nan=False).encode()


def _scalars(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and v is not None}


def _champion_comparison(payload: dict[str, Any], ctx: TaskContext, outcome: Any) -> dict | None:
    """Score the model that is in production on this run's held-out test rows. Never fails the
    run: if the champion can't be loaded or scored, the comparison says so instead."""
    champion_id = payload.get("champion_model_id")
    if not champion_id:
        return None
    ref = {"model_id": champion_id, "version": payload.get("champion_version")}
    job = ctx.queue.find_train_job(champion_id, ctx.tenant_id)
    if job is None or job["status"] != "done" or not job["output_key"]:
        return {"status": "not_comparable", "champion": ref,
                "reason": "the production model's files could not be found"}  # fmt: skip
    try:
        prefix = job["output_key"]
        meta = json.loads(ctx.store.get(f"{prefix}/meta.json"))
        pipe = joblib.load(io.BytesIO(ctx.store.get(f"{prefix}/model.joblib")))
    except Exception as exc:  # corrupt, missing or from an incompatible library version
        why = f"the production model could not be loaded ({type(exc).__name__})"
        return {"status": "not_comparable", "champion": ref, "reason": why}
    if meta.get("task_type") == "forecast" or outcome.task == "forecast":
        return {"status": "not_comparable", "champion": ref,
                "reason": "forecast models are not compared on a shared test set"}  # fmt: skip
    return compare_to_champion(outcome, pipe, meta, ref)


def train_task(payload: dict[str, Any], ctx: TaskContext) -> None:
    """Train by running the AutoML engine: several candidates, tuned and compared on the
    training data, then one look at an untouched test set and a promotion gate.

    payload: dataset_id, model_id and either a ``task_spec`` or the older target + task
    ("classification" | "regression"). Everything about the run is written to the
    experiments tables; the winning model and its metadata go to this attempt's prefix.
    A retried job starts again from scratch.
    """
    ctx.progress(5, "loading dataset")
    row = ctx.datasets.get(ctx.tenant_id, payload["dataset_id"])
    if row is None:
        raise PermanentTaskError("dataset not found")
    try:
        df = read_dataset(ctx.store, row["object_key"])
    except (IntegrityError, ObjectNotFound) as exc:
        # Retrying would read the same bad bytes.
        raise PermanentTaskError(f"dataset file failed verification: {exc}") from exc

    try:
        if payload.get("task_spec"):
            spec = TaskSpec.model_validate(payload["task_spec"])
        else:
            spec = spec_from_legacy(df, payload["target"], payload["task"])
        legacy = "regression" if spec.task == "regression" else "classification"
        report = ctx.datasets.get_report(
            ctx.tenant_id, payload["dataset_id"], spec.target, legacy
        ) or ctx.datasets.get_report(ctx.tenant_id, payload["dataset_id"], None, None)
        excluded = (report or {}).get("excluded_columns") or {}
        # The target can never be excluded from itself; the time/entity columns are handled
        # by the engine.
        outcome = run_experiment(df, spec, excluded=excluded, progress=ctx.progress)
    except (TrainingError, ValueError) as exc:
        raise PermanentTaskError(str(exc)) from exc

    ctx.progress(93, "comparing with the model in production")
    comparison = _champion_comparison(payload, ctx, outcome)
    ctx.progress(95, "saving model and experiment")
    buf = io.BytesIO()
    joblib.dump(outcome.model, buf)
    ctx.save("model.joblib", buf.getvalue())
    # What makes a prediction trustworthy: each is its own file, hash-checked when read.
    # Models trained before these existed simply lack them and serve without.
    for fname, part in (("uncertainty.json", outcome.uncertainty),
                        ("reference.json", outcome.reference),
                        ("card.json", outcome.card)):  # fmt: skip
        if part is not None:
            ctx.save(fname, dumps_json(part))
    cfg = outcome.feature_config
    numeric = list(cfg.get("numeric", []))
    experiment_id = ExperimentRepo(ctx.datasets.dsn).save(
        tenant_id=ctx.tenant_id,
        job_id=ctx.job_id,
        attempt=ctx.attempt,
        model_id=payload["model_id"],
        dataset_id=payload["dataset_id"],
        output_key=ctx.prefix,
        outcome=outcome,
        task_spec=spec.model_dump(mode="json"),
        intent_id=payload.get("intent_id"),
        comparison=comparison,
    )
    meta = {
        "dataset_id": payload["dataset_id"],
        "target": spec.target,
        "task": "regression" if spec.task in ("regression", "forecast") else "classification",
        "task_type": spec.task,
        "task_spec": spec.model_dump(mode="json"),
        "numeric_features": numeric,
        "categorical_features": [c for c in outcome.input_columns if c not in numeric],
        "n_train": outcome.split.get("n_train"),
        "n_test": outcome.split.get("n_test"),
        "metrics": _scalars(outcome.test_metrics),
        "primary_metric": outcome.primary_metric,
        "algorithm": outcome.winner,
        "classes": outcome.classes,
        "gate": {"passed": outcome.gate["passed"], "checks": outcome.gate["checks"]},
        "experiment_id": experiment_id,
        "intent_id": payload.get("intent_id"),
        "model_name": payload.get("model_name"),
    }
    ctx.save("meta.json", dumps_json(meta))  # last: it marks the attempt complete


def quality_task(payload: dict[str, Any], ctx: TaskContext) -> None:
    """Build the dataset quality report and store it. payload: dataset_id, target, task
    (target and task are both null for the report that needs no target).

    The report is a pure function of the (immutable) dataset and the thresholds, so it is
    written straight to the database: a retried or late attempt writes the same thing.
    """
    ctx.progress(5, "loading dataset")
    row = ctx.datasets.get(ctx.tenant_id, payload["dataset_id"])
    if row is None:
        raise PermanentTaskError("dataset not found")
    try:
        df = read_dataset_frame(ctx.store, row["object_key"])
    except (IntegrityError, ObjectNotFound) as exc:
        raise PermanentTaskError(f"dataset file failed verification: {exc}") from exc

    ctx.progress(30, "checking data quality")
    target, task = payload.get("target"), payload.get("task")
    try:
        report = build_report(df, target, task)
    except ValueError as exc:  # bad target/task for this dataset: retrying can't help
        raise PermanentTaskError(str(exc)) from exc

    ctx.progress(90, "saving report")
    ctx.datasets.save_report(ctx.tenant_id, payload["dataset_id"], target, task, report, ctx.job_id)


def interpret_intent_task(payload: dict[str, Any], ctx: TaskContext) -> None:
    """One round of the intent conversation: ask the tenant's AI provider to read the request,
    check what comes back with the backend validator, and store the decision on the intent.

    payload: intent_id, round. The result is written to the ``prediction_intents`` row with a
    compare-and-set on (status, round), so a retried, late or cancelled round changes nothing.
    A provider failure is recorded on the intent (with a safe error code) and fails the job
    permanently: the provider layer has already retried, and the person can press retry.
    """
    repo = IntentRepo(ctx.datasets.dsn)
    intent = repo.get(ctx.tenant_id, payload["intent_id"])
    if intent is None:
        raise PermanentTaskError("intent not found")
    round_ = payload["round"]
    if intent["status"] != "interpreting" or intent["rounds"] != round_:
        return  # cancelled, or a newer round exists: nothing to do
    row = ctx.datasets.get(ctx.tenant_id, intent["dataset_id"])
    if row is None:
        repo.fail(ctx.tenant_id, intent["id"], round_, "dataset_missing", "dataset not found")
        raise PermanentTaskError("dataset not found")

    def fail(code: str, message: str) -> PermanentTaskError:
        repo.fail(ctx.tenant_id, intent["id"], round_, code, message)
        return PermanentTaskError(f"{code}: {message}")

    ctx.progress(10, "reading your request")
    report = ctx.datasets.get_report(ctx.tenant_id, intent["dataset_id"], None, None)
    blocked = quality_blockers(report)
    if blocked:  # nothing the provider says could help, so don't send the schema to it at all
        repo.finish_round(
            ctx.tenant_id, intent["id"], round_, status="unsupported",
            turn={"type": "note", "status": "unsupported", "reason": blocked},
            proposal=None, validation=[], questions=[], card=None, reason=blocked,
            provider=None, model=None, prompt_version=None, fallback_used=False,
        )  # fmt: skip
        return
    settings = get_settings()
    service = LLMService(LLMConfigManager(ctx.datasets.dsn, settings, ctx.llm_transport))
    try:
        decision, proposal, result = interpret(
            service,
            ctx.tenant_id,
            profile=row["profile"],
            report=report,
            turns=intent["turns"],
            rounds=round_,
        )
    except (LLMNotConfigured, LLMCredentialInvalid) as exc:
        raise fail(exc.code, str(exc)) from exc
    except LLMError as exc:
        raise fail(exc.code, str(exc)) from exc  # messages are built without provider text
    except SecretsError as exc:
        msg = "stored AI provider credentials could not be read"
        raise fail("secrets_unavailable", msg) from exc

    ctx.progress(90, "checking it against your data")
    turn = {
        "type": "proposal",
        "round": round_,
        "proposal": proposal.model_dump(),
        "issues": [i.message for i in decision.issues],
        "questions": [q.model_dump() for q in decision.questions],
        "status": decision.status,
        "provider": result.provider,
        "model": result.model,
        "prompt_version": PROMPT_VERSION,
        "fallback_used": result.fallback_used,
    }
    repo.finish_round(
        ctx.tenant_id,
        intent["id"],
        round_,
        status=decision.status,
        turn=turn,
        proposal=proposal.model_dump(),
        validation=[i.model_dump() for i in decision.issues],
        questions=[q.model_dump() for q in decision.questions],
        card=decision.card,
        reason=decision.reason,
        provider=result.provider,
        model=result.model,
        prompt_version=PROMPT_VERSION,
        fallback_used=result.fallback_used,
    )


def monitor_task(payload: dict[str, Any], ctx: TaskContext) -> None:
    """Compare the production version of one model with its training data, from the predictions
    it served lately. payload: model_name.

    Writes a monitoring run and brings the model's alerts up to date. A run with too little data
    is recorded as such and leaves the alerts alone. Nothing is retrained or promoted here.
    """
    settings = get_settings()
    name = payload["model_name"]
    versions = ModelVersionRepo(ctx.datasets.dsn)
    prod = versions.production(ctx.tenant_id, name)
    if prod is None:
        return  # nothing is serving under this name any more
    ctx.progress(10, "loading the model's training summary")
    prefix = prod["artifact_key"].rsplit("/", 1)[0]  # the key of model.joblib, minus the file
    try:
        meta = json.loads(ctx.store.get(f"{prefix}/meta.json"))
    except (IntegrityError, ObjectNotFound) as exc:
        raise PermanentTaskError(f"model files failed verification: {exc}") from exc
    try:
        reference = json.loads(ctx.store.get(f"{prefix}/reference.json"))
    except ObjectNotFound:
        reference = None  # trained before monitoring existed: only live error can be checked
    except IntegrityError as exc:
        raise PermanentTaskError(f"model files failed verification: {exc}") from exc

    repo = MonitoringRepo(ctx.datasets.dsn)
    ctx.progress(40, "reading logged predictions")
    rows = repo.window(
        ctx.tenant_id, prod["model_id"], settings.monitor_window_days, settings.monitor_max_rows
    )
    logged = [
        {"features": r["features"], "prediction": r["prediction"], "actual": r["actual"]}
        for r in rows
    ]
    ctx.progress(60, "comparing with training data")
    thresholds = Thresholds(
        psi_warn=settings.monitor_psi_warn,
        psi_drift=settings.monitor_psi_drift,
        min_rows=settings.monitor_min_rows,
        min_actuals=settings.monitor_min_actuals,
    )
    result = analyze(reference, meta, logged, thresholds)
    ctx.progress(90, "saving the report")
    repo.save_run(ctx.tenant_id, name, prod["model_id"], prod["version"], ctx.job_id, result)
    if result["status"] == "ok":
        repo.sync_alerts(ctx.tenant_id, name, prod["model_id"], result["findings"])
    ctx.save("result.json", dumps_json({"status": result["status"], "drift": result["drift"],
                                        "findings": len(result["findings"])}))  # fmt: skip


def sleep_task(payload: dict[str, Any], ctx: TaskContext) -> None:
    """Diagnostic task for tests and failure demos.

    payload: seconds (float), fail_until_attempt (int): fail transiently while
    attempt < N, permanent_fail (bool).
    """
    if payload.get("permanent_fail"):
        raise PermanentTaskError("permanent failure requested")
    if ctx.attempt < payload.get("fail_until_attempt", 0):
        raise RuntimeError(f"transient failure on attempt {ctx.attempt}")
    seconds = float(payload.get("seconds", 0))
    steps = max(int(seconds * 5), 1)
    for i in range(steps):
        ctx.progress(int(100 * i / steps), f"sleeping {i + 1}/{steps}")
        time.sleep(seconds / steps)
    ctx.save("result.txt", f"slept {seconds}s on attempt {ctx.attempt}".encode())


TASKS: dict[str, Callable[[dict[str, Any], TaskContext], None]] = {
    "train": train_task,
    "quality": quality_task,
    "interpret_intent": interpret_intent_task,
    "monitor": monitor_task,
    "sleep": sleep_task,
}
