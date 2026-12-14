"""The intent endpoints and the ``interpret_intent`` job, with a fake network for the AI
provider. Jobs run in this process (``run_jobs``) because a scripted network cannot cross
into a worker's child process; the code path is the same task function the child runs."""

import io
import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from studio.datasets import DatasetRepo
from studio.storage.keys import attempt_prefix
from studio.storage.local import LocalBackend
from studio.storage.objects import ObjectStore
from studio.storage.registry import ObjectRegistry
from studio.worker.queue import Queue
from studio.worker.tasks import TASKS, PermanentTaskError, TaskContext
from tests.conftest import Tenant, make_tenant
from tests.llm_fakes import KEY, Router, anthropic_reply, error, models_reply, openai_reply
from tests.test_automl import transactions

CLAUDE, GROK = "api.anthropic.com", "api.x.ai"

CHURN = {
    "objective_summary": "Predict which customers will stop buying",
    "task_type": "binary",
    "label_recipe": "inactivity_churn",
    "label_recipe_params": {
        "entity_column": "customer",
        "time_column": "date",
        "window_days": 60,
    },  # fmt: skip
    "assumptions": ["A customer who has not bought for 60 days is lost"],
}
FRAUD = {
    "objective_summary": "Predict fraudulent orders",
    "task_type": "binary",
    "target_column": "is_fraud",
}


def csv_upload(client, df: pd.DataFrame, name="d.csv"):
    data = df.to_csv(index=False).encode()
    r = client.post("/datasets", files={"file": (name, io.BytesIO(data), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()


def fraud_frame(n=400, seed=3):
    rng = np.random.default_rng(seed)
    amount = rng.integers(5, 500, n)
    return pd.DataFrame({
        "amount": amount,
        "country": rng.choice(["fr", "de", "es"], n),
        "is_fraud": (amount > 400) | (rng.random(n) < 0.05),
    })  # fmt: skip


@pytest.fixture
def router():
    return Router()


@pytest.fixture
def env(clean_db, storage_root, router, auth):
    app = create_app(storage_root, clean_db, llm_transport=router.transport)
    acme = make_tenant(auth, "acme")
    admin = TestClient(app, headers=acme.h)
    key = admin.post("/users", json={"email": "m@acme.example.com", "role": "member"}).json()
    return SimpleNamespace(
        app=app,
        auth=auth,
        dsn=clean_db,
        admin=admin,
        member=TestClient(app, headers=Tenant.headers(key["api_key"])),
        queue=Queue(clean_db),
        store=ObjectStore(LocalBackend(storage_root), ObjectRegistry(clean_db)),
        router=router,
    )


def run_jobs(env, tenant_transport=True) -> list[str]:
    """Run every queued job to the end in this process, like a worker would."""
    ran = []
    while job := env.queue.claim("inline"):
        attempt = job["attempts"]
        ctx = TaskContext(
            env.queue, env.store, DatasetRepo(env.dsn), job["id"], attempt, job["tenant_id"],
            attempt_prefix(job["tenant_id"], job["id"], attempt),
            llm_transport=env.router.transport if tenant_transport else None,
        )  # fmt: skip
        try:
            TASKS[job["task_name"]](job["payload"], ctx)
            env.queue.complete(job["id"], attempt, ctx.prefix)
        except PermanentTaskError as exc:
            env.queue.fail(job["id"], attempt, str(exc), retryable=False)
        ran.append(job["task_name"])
    return ran


def configure_ai(env, client=None, model="claude-x"):
    """A working Claude credential, active for the intent feature."""
    client = client or env.admin
    env.router.script(CLAUDE, models_reply(model), anthropic_reply({"ok": True}))
    cid = client.post("/llm/credentials", json={"provider": "anthropic", "api_key": KEY})
    cid = cid.json()["credential_id"]
    r = client.put("/llm/active/intent", json={"credential_id": cid, "model": model})
    assert r.status_code == 200, r.text
    env.router.requests.clear()
    return cid


def say(env, *replies):
    """What the model will answer on the next calls (the last one repeats)."""
    env.router.script(CLAUDE, *[anthropic_reply(r) for r in replies])


def model_calls(env) -> list[dict]:
    return [json.loads(r.content) for r in env.router.to(CLAUDE) if r.url.path == "/v1/messages"]


@pytest.fixture
def churn_ds(env):
    configure_ai(env)
    ds = csv_upload(env.admin, transactions(), "tx.csv")
    run_jobs(env)  # the upload-time quality report
    return ds


def start(env, ds, text="which customers will stop buying in the next 60 days", client=None):
    r = (client or env.admin).post(f"/datasets/{ds['dataset_id']}/intents", json={"text": text})
    assert r.status_code == 202, r.text
    return r.json()["intent_id"]


def intent(env, intent_id, client=None):
    r = (client or env.admin).get(f"/intents/{intent_id}")
    assert r.status_code == 200, r.text
    return r.json()


def answer(env, intent_id, answers, status=202, client=None):
    r = (client or env.admin).post(f"/intents/{intent_id}/answers", json={"answers": answers})
    assert r.status_code == status, r.text
    return r.json()


def to_proposed(env, ds):
    """The whole churn conversation up to the interpretation card."""
    say(env, CHURN)
    iid = start(env, ds)
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "needs_clarification", v
    answer(
        env, iid, [{"question_id": v["questions"][0]["id"], "answer": "No purchase for 60 days"}]
    )
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "proposed", v
    return iid, v


# ---- the whole journey ---------------------------------------------------------------------


def test_from_a_sentence_to_a_trained_model_the_experiment_carries_the_confirmed_task(
    env, churn_ds, caplog
):
    caplog.set_level(logging.DEBUG)
    seen = []
    say(env, CHURN)
    r = env.admin.post(
        f"/datasets/{churn_ds['dataset_id']}/intents",
        json={"text": "which customers will stop buying in the next 60 days"},
    )
    assert r.status_code == 202
    iid, job_id = r.json()["intent_id"], r.json()["job_id"]
    assert env.admin.get(f"/jobs/{job_id}").json()["task"] == "interpret_intent"
    assert intent(env, iid)["status"] == "interpreting"

    assert run_jobs(env) == ["interpret_intent"]
    v = intent(env, iid)
    seen.append(json.dumps(v))
    # the churn definition is never assumed, even though the model proposed 60 days
    assert v["status"] == "needs_clarification" and v["card"] is None and v["task_spec"] is None
    (q,) = v["questions"]
    assert q["id"] == "def:inactivity_churn" and "stopped buying" in q["text"]
    assert q["options"][0] == "No purchase for 60 days"
    assert v["provider"] == "anthropic" and v["model"] == "claude-x"
    assert v["prompt_version"].startswith("intent-") and v["round"] == 1

    # not confirmed, so it cannot train
    t = env.admin.post("/models/train", json={"intent_id": iid})
    assert t.status_code == 409 and t.json()["code"] == "intent_not_confirmed"

    answer(env, iid, [{"question_id": q["id"], "answer": q["options"][0]}])
    run_jobs(env)
    v = intent(env, iid)
    seen.append(json.dumps(v))
    assert v["status"] == "proposed" and v["round"] == 2 and v["questions"] == []
    rows = {r["label"]: r["value"] for r in v["card"]["rows"]}
    assert rows["Definition: window_days"] == "60" and rows["The answer is"] == "a yes/no outcome"
    assert v["card"]["assumptions"] == CHURN["assumptions"]
    assert [h["question"] is None for h in v["history"]] == [True, False]

    c = env.admin.post(f"/intents/{iid}/confirm")
    assert c.status_code == 200, c.text
    done = c.json()
    seen.append(json.dumps(done))
    spec = done["task_spec"]
    assert done["status"] == "confirmed" and done["confirmed_at"]
    assert spec["source"] == "intent" and spec["label_recipe"]["id"] == "inactivity_churn"
    assert spec["label_recipe"]["params"]["window_days"] == 60 and spec["target"] is None
    assert env.admin.post(f"/intents/{iid}/confirm").json()["task_spec"] == spec  # idempotent

    t = env.admin.post("/models/train", json={"intent_id": iid})
    assert t.status_code == 202, t.text
    model_id = t.json()["model_id"]
    assert run_jobs(env) == ["train"]
    meta = env.admin.get(f"/models/{model_id}").json()
    assert meta["intent_id"] == iid and meta["task_spec"] == spec
    exp = env.admin.get(f"/models/{model_id}/experiment").json()
    assert exp["intent_id"] == iid and exp["task_spec"] == spec
    assert exp["gate"]["checks"] and exp["winner"]  # AutoML picked it, not the model

    # the provider saw column names and statistics, never a row, and never anything of ours
    sent = json.dumps(model_calls(env))
    assert "customer" in sent and "window_days" in sent
    ids = [v for v in transactions()["customer"].unique() if len(v) >= 3]
    assert ids and not any(v in sent for v in ids)
    assert KEY not in " ".join(seen) + caplog.text
    # the model made exactly the two calls the conversation needed
    assert len(model_calls(env)) == 2


def test_the_second_call_carries_the_persons_answer_and_the_first_reply(env, churn_ds):
    say(env, CHURN)
    iid = start(env, churn_ds)
    run_jobs(env)
    q = intent(env, iid)["questions"][0]
    answer(env, iid, [{"question_id": q["id"], "answer": "No purchase for 90 days"}])
    run_jobs(env)
    first, second = model_calls(env)
    assert [m["role"] for m in first["messages"]] == ["user"]
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    assert "No purchase for 90 days" in second["messages"][2]["content"]
    assert "stop buying in the next 60 days" in second["messages"][0]["content"]
    assert first["tools"][0]["input_schema"]["properties"]["task_type"]  # schema was sent


# ---- no provider, a broken provider ------------------------------------------------------


def test_without_a_provider_nothing_is_stored_and_the_guided_form_is_the_way(env):
    ds = csv_upload(env.admin, fraud_frame())
    r = env.admin.post(f"/datasets/{ds['dataset_id']}/intents", json={"text": "find fraud"})
    assert r.status_code == 409 and r.json()["code"] == "llm_not_configured"
    with psycopg.connect(env.dsn) as conn:
        assert conn.execute("SELECT count(*) FROM prediction_intents").fetchone()[0] == 0
    # the guided form is untouched
    t = env.admin.post("/models/train", json={"dataset_id": ds["dataset_id"], "target": "is_fraud",
                                              "task": "classification"})  # fmt: skip
    assert t.status_code == 202


def test_removing_the_credential_mid_conversation_keeps_the_intent_intact(env):
    cid = configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, {**FRAUD, "questions": [{"text": "Which country?"}]})
    iid = start(env, ds)
    run_jobs(env)
    q = intent(env, iid)["questions"][0]
    assert env.admin.delete(f"/llm/credentials/{cid}").status_code == 200
    r = env.admin.post(f"/intents/{iid}/answers",
                       json={"answers": [{"question_id": q["id"], "answer": "fr"}]})  # fmt: skip
    assert r.status_code == 409 and r.json()["code"] == "llm_not_configured"
    v = intent(env, iid)
    assert v["status"] == "needs_clarification" and v["round"] == 1 and v["questions"][0] == q


def test_a_rejected_key_fails_the_intent_without_touching_data_or_experiments(env, caplog):
    caplog.set_level(logging.DEBUG)
    cid = configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    env.router.script(CLAUDE, error(401, "authentication_error"))
    iid = start(env, ds)
    job_id = intent(env, iid)["job_id"]
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "failed" and v["error"]["code"] == "llm_credential_invalid"
    assert env.admin.get(f"/jobs/{job_id}").json()["status"] == "failed"
    assert env.admin.get("/llm/credentials").json()[0]["status"] == "invalid"
    with psycopg.connect(env.dsn) as conn:
        assert conn.execute("SELECT count(*) FROM experiments").fetchone()[0] == 0
    assert env.admin.get(f"/datasets/{ds['dataset_id']}").status_code == 200
    # every intent endpoint now says why, and the person is not stuck: replace the key, retry
    r = env.admin.post(f"/intents/{iid}/retry")
    assert r.status_code == 409 and r.json()["code"] == "llm_credential_invalid"
    env.router.script(CLAUDE, models_reply("claude-x"), anthropic_reply({"ok": True}))
    assert (
        env.admin.put(f"/llm/credentials/{cid}", json={"api_key": KEY[:-1] + "Z"}).status_code
        == 200
    )
    say(env, FRAUD)
    assert env.admin.post(f"/intents/{iid}/retry").status_code == 202
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "proposed" and v["error"] is None and v["round"] == 1
    assert KEY not in caplog.text and "SECRET-DETAIL" not in caplog.text


def test_an_outage_is_a_clear_failure_that_can_be_retried(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    env.router.script(CLAUDE, error(503, "overloaded"))
    iid = start(env, ds)
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "failed" and v["error"]["code"] == "provider_unavailable"
    assert "SECRET-DETAIL" not in json.dumps(v)
    say(env, FRAUD)
    env.admin.post(f"/intents/{iid}/retry")
    run_jobs(env)
    assert intent(env, iid)["status"] == "proposed"
    assert env.admin.post(f"/intents/{iid}/retry").status_code == 409  # only a failed one


def test_a_fallback_provider_is_used_and_recorded_on_the_intent(env):
    configure_ai(env)
    env.router.script(GROK, models_reply("g"), openai_reply({"ok": True}))
    g = env.admin.post("/llm/credentials", json={"provider": "grok", "api_key": KEY}).json()
    cid = env.admin.get("/llm/credentials").json()
    primary = next(c for c in cid if c["provider"] == "anthropic")["credential_id"]
    env.router.script(CLAUDE, models_reply("claude-x"), anthropic_reply({"ok": True}))
    r = env.admin.put("/llm/active/intent", json={
        "credential_id": primary, "model": "claude-x",
        "fallbacks": [{"credential_id": g["credential_id"], "model": "g"}]})  # fmt: skip
    assert r.status_code == 200, r.text
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    env.router.script(CLAUDE, error(503, "overloaded"))
    env.router.script(GROK, openai_reply(FRAUD))
    iid = start(env, ds)
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "proposed" and v["fallback_used"] is True and v["provider"] == "grok"
    assert "fallback_used" in [a["action"] for a in env.admin.get("/llm/audit").json()]


def test_a_job_that_dies_without_a_result_shows_as_failed(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)  # the upload's quality report
    iid = start(env, ds)
    job = env.queue.claim("w")
    assert job["task_name"] == "interpret_intent"
    env.queue.fail(job["id"], job["attempts"], "worker crashed", retryable=False)
    v = intent(env, iid)
    assert v["status"] == "failed" and v["error"]["code"] == "job_failed"


# ---- the model's mistakes are questions, never silent repairs ---------------------------------


def test_an_invented_column_is_asked_about_and_the_answer_reaches_the_model(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, {**FRAUD, "target_column": "did_commit_fraud"}, FRAUD)
    iid = start(env, ds, "who commits fraud")
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "needs_clarification" and v["card"] is None
    (q,) = v["questions"]
    assert "did_commit_fraud" in q["text"] and "is_fraud" in q["options"]
    assert v["issues"][0]["code"] == "missing_column"
    answer(env, iid, [{"question_id": q["id"], "answer": "is_fraud"}])
    run_jobs(env)
    second = model_calls(env)[1]["messages"][-1]["content"]
    assert "did_commit_fraud" in second and "is_fraud" in second  # the check and the answer
    v = intent(env, iid)
    assert v["status"] == "proposed"
    assert env.admin.post(f"/intents/{iid}/confirm").json()["task_spec"]["target"] == "is_fraud"


def test_a_request_the_data_cannot_support_is_unsupported_with_the_reason(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame().drop(columns="is_fraud"))
    run_jobs(env)
    say(env, {"unsupported_reason": "There is no column that says which orders were fraud."})
    iid = start(env, ds, "find suspicious transactions")
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "unsupported" and "no column" in v["reason"] and v["card"] is None
    assert env.admin.post(f"/intents/{iid}/confirm").status_code == 409
    assert answer(env, iid, [{"answer": "x"}], status=409)["code"] == "intent_state"
    assert env.admin.post("/models/train", json={"intent_id": iid}).status_code == 409
    assert env.admin.post(f"/intents/{iid}/cancel").json()["status"] == "cancelled"


def test_a_dataset_that_fails_quality_never_reaches_the_provider(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame(n=12))  # fewer rows than the trainer's floor
    run_jobs(env)
    iid = start(env, ds)
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "unsupported" and "quality" in v["reason"]
    assert model_calls(env) == [] and v["provider"] is None


def test_asking_to_change_a_proposal_goes_back_to_the_model(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, FRAUD, {**FRAUD, "task_type": "multiclass", "target_column": "country"})
    iid = start(env, ds)
    run_jobs(env)
    assert intent(env, iid)["status"] == "proposed"
    bad = env.admin.post(f"/intents/{iid}/answers",
                         json={"answers": [{"question_id": "nope", "answer": "x"}]})  # fmt: skip
    assert bad.status_code == 422  # a proposal has no open questions
    answer(env, iid, [{"answer": "No, predict the country instead"}])
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "proposed" and v["round"] == 2
    assert (
        "The owner wants this changed: No, predict the country"
        in (model_calls(env)[1]["messages"][-1]["content"])
    )
    spec = env.admin.post(f"/intents/{iid}/confirm").json()["task_spec"]
    assert spec["task"] == "multiclass" and spec["target"] == "country"


def test_answers_are_checked_against_the_open_questions(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, {**FRAUD, "questions": [{"text": "Which country?"}, {"text": "Since when?"}]})
    iid = start(env, ds)
    run_jobs(env)
    ids = [q["id"] for q in intent(env, iid)["questions"]]
    assert len(ids) == 2
    answer(env, iid, [{"question_id": "zzz", "answer": "x"}], status=422)
    answer(env, iid, [{"question_id": ids[0], "answer": "x"},
                      {"question_id": ids[0], "answer": "y"}], status=422)  # fmt: skip
    answer(env, iid, [], status=422)
    answer(env, iid, [{"question_id": ids[0], "answer": "  "}], status=422)
    assert intent(env, iid)["round"] == 1  # none of that started a round
    answer(env, iid, [{"question_id": ids[0], "answer": "fr"}])  # answering one is enough
    assert intent(env, iid)["status"] == "interpreting"
    answer(env, iid, [{"question_id": ids[1], "answer": "x"}], status=409)  # already moved on


def test_five_rounds_is_the_limit_and_then_the_guided_form_is_offered(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, {**FRAUD, "questions": [{"text": "Are you sure?"}]})
    iid = start(env, ds)
    for n in range(1, 5):
        run_jobs(env)
        v = intent(env, iid)
        assert v["status"] == "needs_clarification" and v["round"] == n
        answer(env, iid, [{"question_id": v["questions"][0]["id"], "answer": "yes"}])
    run_jobs(env)
    v = intent(env, iid)
    assert v["status"] == "unsupported" and v["round"] == 5 and "guided form" in v["reason"]
    assert len(model_calls(env)) == 5
    assert answer(env, iid, [{"answer": "again"}], status=409)["code"] == "intent_state"


# ---- state machine: confirm, cancel, stale work ------------------------------------------------


def test_confirm_is_validated_again_and_only_for_a_proposal(env, churn_ds):
    say(env, CHURN)
    iid = start(env, churn_ds)
    assert env.admin.post(f"/intents/{iid}/confirm").status_code == 409  # still interpreting
    run_jobs(env)
    assert env.admin.post(f"/intents/{iid}/confirm").status_code == 409  # a question is open
    q = intent(env, iid)["questions"][0]
    answer(env, iid, [{"question_id": q["id"], "answer": q["options"][0]}])
    run_jobs(env)
    # the data's verdict changes before the person confirms: the quality report now fails
    with psycopg.connect(env.dsn, autocommit=True) as conn:
        conn.execute(
            "UPDATE dataset_reports SET report = jsonb_set(report, '{summary,fails}', "
            "'[\"row_count\"]') WHERE dataset_id = %s AND target = '' AND task = ''",
            (churn_ds["dataset_id"],),
        )
    r = env.admin.post(f"/intents/{iid}/confirm")
    assert r.status_code == 422 and r.json()["detail"][0]["code"] == "quality_fail:row_count"
    assert intent(env, iid)["status"] == "proposed" and intent(env, iid)["task_spec"] is None


def test_cancelling_while_the_model_is_working_discards_its_late_answer(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, FRAUD)
    iid = start(env, ds)
    job_id = intent(env, iid)["job_id"]
    c = env.admin.post(f"/intents/{iid}/cancel")
    assert c.status_code == 200 and c.json()["status"] == "cancelled"
    assert env.admin.get(f"/jobs/{job_id}").json()["cancel_requested"] is True
    # even if the job ran anyway, a cancelled intent is not revived
    ctx = TaskContext(env.queue, env.store, DatasetRepo(env.dsn), job_id, 1, "acme", "p",
                      llm_transport=env.router.transport)  # fmt: skip
    TASKS["interpret_intent"]({"intent_id": iid, "round": 1}, ctx)
    assert intent(env, iid)["status"] == "cancelled" and model_calls(env) == []
    assert env.admin.post(f"/intents/{iid}/cancel").json()["status"] == "cancelled"  # idempotent
    assert env.admin.post(f"/intents/{iid}/confirm").status_code == 409


def test_a_stale_round_changes_nothing(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, {**FRAUD, "questions": [{"text": "Which?"}]})
    iid = start(env, ds)
    run_jobs(env)
    assert len(model_calls(env)) == 1
    ctx = TaskContext(env.queue, env.store, DatasetRepo(env.dsn), 1, 1, "acme", "p",
                      llm_transport=env.router.transport)  # fmt: skip
    TASKS["interpret_intent"]({"intent_id": iid, "round": 1}, ctx)  # it is no longer interpreting
    assert len(model_calls(env)) == 1 and intent(env, iid)["status"] == "needs_clarification"
    with pytest.raises(PermanentTaskError):
        TASKS["interpret_intent"]({"intent_id": "0" * 32, "round": 1}, ctx)


def test_a_confirmed_task_trains_even_after_the_provider_is_gone(env, churn_ds):
    iid, _ = to_proposed(env, churn_ds)
    env.admin.post(f"/intents/{iid}/confirm")
    for c in env.admin.get("/llm/credentials").json():
        env.admin.delete(f"/llm/credentials/{c['credential_id']}")
    t = env.admin.post("/models/train", json={"intent_id": iid})
    assert t.status_code == 202, t.text
    run_jobs(env)
    assert env.admin.get(f"/jobs/{t.json()['job_id']}").json()["status"] == "done"
    # training twice from one intent is allowed: two models, one frozen task
    assert env.admin.post("/models/train", json={"intent_id": iid}).status_code == 202


# ---- who can do what, and tenant isolation -------------------------------------------------------


def test_any_member_can_use_the_engine_but_only_admins_touch_the_provider(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, FRAUD)
    iid = start(env, ds, client=env.member)
    run_jobs(env)
    assert intent(env, iid, client=env.member)["status"] == "proposed"
    assert env.member.post(f"/intents/{iid}/confirm").status_code == 200
    assert env.member.get("/llm/credentials").status_code == 403


def test_another_tenant_sees_nothing_of_an_intent(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, FRAUD)
    iid = start(env, ds)
    run_jobs(env)
    env.admin.post(f"/intents/{iid}/confirm")
    globex = TestClient(env.app, headers=make_tenant(env.auth, "globex").h)
    configure_ai(env, client=globex)
    for method, path, body in [
        ("get", f"/intents/{iid}", None),
        ("post", f"/intents/{iid}/answers", {"answers": [{"answer": "x"}]}),
        ("post", f"/intents/{iid}/confirm", None),
        ("post", f"/intents/{iid}/cancel", None),
        ("post", f"/intents/{iid}/retry", None),
        ("post", "/models/train", {"intent_id": iid}),
        ("post", "/models/train", {"intent_id": iid, "dataset_id": ds["dataset_id"]}),
        ("post", f"/datasets/{ds['dataset_id']}/intents", {"text": "predict fraud"}),
    ]:
        r = getattr(globex, method)(path, **({"json": body} if body else {}))
        assert r.status_code == 404, (path, r.status_code, r.text)
    assert intent(env, iid)["status"] == "confirmed"  # untouched
    assert globex.get("/intents/not-an-id").status_code == 404


def test_the_train_request_takes_exactly_one_form(env, churn_ds):
    iid, _ = to_proposed(env, churn_ds)
    env.admin.post(f"/intents/{iid}/confirm")
    ds = churn_ds["dataset_id"]
    other = csv_upload(env.admin, fraud_frame())["dataset_id"]
    mixed = {"intent_id": iid, "target": "amount", "task": "regression"}
    assert env.admin.post("/models/train", json=mixed).status_code == 422
    assert env.admin.post("/models/train", json={"intent_id": iid, "dataset_id": other}
                          ).status_code == 422  # fmt: skip
    assert env.admin.post("/models/train", json={}).status_code == 422
    assert env.admin.post("/models/train", json={"target": "amount", "task": "regression"}
                          ).status_code == 422  # no dataset  # fmt: skip
    assert env.admin.post("/models/train", json={"intent_id": iid, "dataset_id": ds}
                          ).status_code == 202  # fmt: skip


def test_intent_text_is_bounded(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    for text in ["", "  ", "x" * 2001]:
        r = env.admin.post(f"/datasets/{ds['dataset_id']}/intents", json={"text": text})
        assert r.status_code == 422
    assert env.admin.post("/datasets/" + "0" * 32 + "/intents", json={"text": "hello there"}
                          ).status_code == 404  # fmt: skip


def test_a_retry_reruns_the_same_round_and_a_stale_job_cannot_fail_it(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    env.router.script(CLAUDE, error(503, "overloaded"))
    iid = start(env, ds)
    run_jobs(env)
    assert intent(env, iid)["status"] == "failed"
    say(env, FRAUD)
    env.admin.post(f"/intents/{iid}/retry")
    v = intent(env, iid)  # read before the new job ran: the old failed job must not count
    assert v["status"] == "interpreting" and v["round"] == 1
    run_jobs(env)
    assert intent(env, iid)["status"] == "proposed"


def test_a_stale_request_cannot_act_on_a_newer_round(env):
    from studio.intent.repo import IntentRepo

    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    run_jobs(env)
    say(env, {**FRAUD, "questions": [{"text": "Which?"}]})
    iid = start(env, ds)
    run_jobs(env)
    repo = IntentRepo(env.dsn)
    allowed = ("needs_clarification",)
    assert repo.start_round("acme", iid, allowed, None, expected_round=7) is None
    assert repo.start_round("acme", iid, allowed, None, expected_round=1)["rounds"] == 2


def test_an_intent_that_was_never_queued_does_not_stay_interpreting_forever(env):
    configure_ai(env)
    ds = csv_upload(env.admin, fraud_frame())
    from studio.intent.repo import IntentRepo

    row = IntentRepo(env.dsn).create("acme", ds["dataset_id"], "predict fraud", "u")
    assert intent(env, row["id"])["status"] == "interpreting"  # fresh: give it time
    with psycopg.connect(env.dsn, autocommit=True) as conn:
        conn.execute("UPDATE prediction_intents SET updated_at = now() - interval '5 minutes'")
    v = intent(env, row["id"])
    assert v["status"] == "failed" and v["error"]["code"] == "job_failed"
