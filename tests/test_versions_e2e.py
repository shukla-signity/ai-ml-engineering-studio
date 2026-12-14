"""The whole 5D loop with real training: train, serve by name, append rows, check whether to
retrain, retrain against the champion, promote, roll back."""

import dataclasses
import io

import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from studio.datasets import DatasetRepo
from studio.ml.automl import run_experiment
from studio.ml.automl.run import spec_from_legacy
from studio.ml.compare import compare_to_champion
from studio.storage.keys import attempt_prefix
from studio.versions import ModelVersionRepo
from studio.worker.tasks import TASKS, PermanentTaskError, TaskContext
from tests.conftest import make_tenant
from tests.test_train import make_df


def run_jobs(queue, store, dsn) -> list[str]:
    """Run every queued job to the end in this process, like a worker would."""
    ran = []
    while job := queue.claim("inline"):
        attempt = job["attempts"]
        prefix = attempt_prefix(job["tenant_id"], job["id"], attempt)
        ctx = TaskContext(
            queue, store, DatasetRepo(dsn), job["id"], attempt, job["tenant_id"], prefix
        )
        try:
            TASKS[job["task_name"]](job["payload"], ctx)
            queue.complete(job["id"], attempt, prefix)
        except PermanentTaskError as exc:
            queue.fail(job["id"], attempt, str(exc), retryable=False)
        ran.append(job["task_name"])
    return ran


def csv_file(df) -> dict:
    return {"file": ("d.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")}


@pytest.fixture
def client(clean_db, storage_root, auth):
    return TestClient(create_app(storage_root, clean_db), headers=make_tenant(auth, "acme").h)


def test_train_serve_append_retrain_compare_promote_and_roll_back(
    client, worker, queue, store, clean_db
):
    # -- v1, trained by a real worker process: it must register itself without any API call
    ds1 = client.post("/datasets", files=csv_file(make_df(300, seed=0))).json()
    assert worker.run_once() is True  # the upload's quality report
    r = client.post(
        "/models/train",
        json={"dataset_id": ds1["dataset_id"], "target": "spend", "task": "regression",
              "model_name": "spend-model"},
    )  # fmt: skip
    assert r.status_code == 202 and r.json()["model_name"] == "spend-model"
    v1_id = r.json()["model_id"]
    assert worker.run_once() is True
    registered = ModelVersionRepo(clean_db).by_model_id("acme", v1_id)
    assert registered and (registered["model_name"], registered["version"]) == ("spend-model", 1)
    assert registered["status"] == "production"

    # -- serving by name and by id gives the same answers
    rows = {"rows": [{"age": 40, "city": "a"}, {"age": 60, "city": "c"}]}
    by_name = client.post("/models/spend-model/predict", json=rows).json()
    by_id = client.post(f"/models/{v1_id}/predict", json=rows).json()
    assert by_name["predictions"] == by_id["predictions"] and by_name["version"] == 1
    assert by_name["model_id"] == v1_id and "version" not in by_id
    assert client.get("/models/spend-model").json()["version"] == 1
    assert client.get(f"/models/{v1_id}").json()["model_id"] == v1_id  # legacy path unchanged
    assert client.get("/models/spend-model/experiment").json()["model_id"] == v1_id
    assert client.get("/models").json()["models"][0]["production_version"] == 1

    # -- nothing changed yet, so no retraining is needed
    check = client.get("/models/spend-model/retrain-check").json()
    assert check["decision"]["retrain"] is False and check["dataset_id"] == ds1["dataset_id"]
    r = client.post("/models/spend-model/retrain")
    assert r.status_code == 409 and r.json()["code"] == "retrain_not_needed"

    # -- 50% more rows arrive
    more = client.post(f"/datasets/{ds1['dataset_id']}/append", files=csv_file(make_df(150, 1)))
    assert more.status_code == 201, more.text
    ds2 = more.json()
    assert ds2["rows"] > 300 and ds2["parent_id"] == ds1["dataset_id"]
    check = client.get("/models/spend-model/retrain-check").json()
    assert check["dataset_id"] == ds2["dataset_id"]  # found the newer version on its own
    assert check["decision"]["retrain"] is True and check["decision"]["added_pct"] >= 20
    # the new dataset's quality report must exist before it is trained on
    r = client.post("/models/spend-model/retrain")
    assert r.status_code == 409 and r.json()["code"] == "report_pending"
    assert "quality" in run_jobs(queue, store, clean_db)

    r = client.post("/models/spend-model/retrain")
    assert r.status_code == 202, r.text
    assert r.json()["dataset_id"] == ds2["dataset_id"] and r.json()["decision"]["retrain"]
    v2_id = r.json()["model_id"]
    assert run_jobs(queue, store, clean_db) == ["train"]

    versions = {
        v["version"]: v for v in client.get("/models/spend-model/versions").json()["versions"]
    }
    assert versions[1]["status"] == "production"
    v2 = versions[2]
    assert v2["model_id"] == v2_id and v2["dataset_id"] == ds2["dataset_id"]
    assert v2["status"] in ("candidate", "rejected")  # serving is unchanged until promoted
    assert client.post("/models/spend-model/predict", json=rows).json()["model_id"] == v1_id

    # -- the challenger was scored against the champion on its own held-out test rows
    cmp = v2["comparison"]
    assert cmp["status"] == "compared", cmp
    assert cmp["champion"]["model_id"] == v1_id and cmp["champion"]["version"] == 1
    assert cmp["metric"] == "mae" and cmp["n_test"] > 0 and cmp["challenger"]["score"] > 0
    assert client.get(f"/models/{v2_id}/experiment").json()["comparison"] == cmp

    if v2["status"] == "candidate":  # (the gate is a property of the data; both outcomes are valid)
        r = client.post("/models/spend-model/versions/2/promote")
        if cmp["delta"] >= 0:
            assert r.status_code == 200 and r.json()["status"] == "production"
        else:
            assert r.status_code == 409 and r.json()["code"] == "challenger_not_better"
            r = client.post(
                "/models/spend-model/versions/2/promote",
                json={"force": True, "reason": "testing the override"},
            )
            assert r.status_code == 200
        assert client.post("/models/spend-model/predict", json=rows).json()["model_id"] == v2_id

        # -- rolling back serves the old model again, and v2 is archived, not deleted
        r = client.post("/models/spend-model/rollback", json={"reason": "test"})
        assert r.status_code == 200 and r.json()["version"] == 1
        assert client.post("/models/spend-model/predict", json=rows).json()["model_id"] == v1_id
        status = {v["version"]: v["status"] for v in
                  client.get("/models/spend-model/versions").json()["versions"]}  # fmt: skip
        assert status == {1: "production", 2: "archived"}
        assert client.get(f"/models/{v2_id}").status_code == 200  # an archived model still loads
    else:
        r = client.post(
            "/models/spend-model/versions/2/promote", json={"force": True, "reason": "x"}
        )
        assert r.json()["code"] == "gate_failed"

    events = [e["action"] for e in client.get("/models/spend-model/history").json()["events"]]
    assert events.count("register") == 2


# ---- the comparison itself, on a model trained once ----------------------------------------


@pytest.fixture(scope="module")
def trained():
    df = make_df(200)
    return run_experiment(df, spec_from_legacy(df, "spend", "regression"))


def meta_of(o, **over):
    cfg = o.feature_config
    base = {
        "task_type": o.task,
        "numeric_features": cfg["numeric"],
        "categorical_features": [c for c in o.input_columns if c not in cfg["numeric"]],
        "classes": o.classes,
    }
    return {**base, **over}


REF = {"model_id": "c" * 32, "version": 1}


def test_the_same_model_ties_with_itself_on_the_same_rows(trained):
    out = compare_to_champion(trained, trained.model, meta_of(trained), REF)
    assert out["status"] == "compared" and out["metric"] == "mae"
    assert out["delta"] == pytest.approx(0.0) and out["challenger_not_worse"] is True
    assert out["champion"]["score"] == pytest.approx(out["challenger"]["score"])
    assert out["n_test"] == trained.split["n_test"]


def test_a_worse_champion_loses_and_a_better_one_wins(trained):
    class Constant:  # always predicts a bad number
        def predict(self, X):
            return [1e6] * len(X)

    weak = compare_to_champion(trained, Constant(), meta_of(trained), REF)
    assert weak["delta"] > 0  # the challenger is far ahead of a useless champion
    worse_challenger = dataclasses.replace(
        trained, test_metrics={**trained.test_metrics, "mae": trained.test_metrics["mae"] * 3}
    )
    strong = compare_to_champion(worse_challenger, trained.model, meta_of(trained), REF)
    assert strong["delta"] < 0 and strong["challenger_not_worse"] is False
    assert "worse than" in strong["note"]


@pytest.mark.parametrize(
    ("meta_over", "outcome_over", "reason"),
    [
        ({"task_type": "forecast"}, {}, "forecast model"),
        ({"numeric_features": ["age", "not_a_column"]}, {}, "not_a_column"),
        ({}, {"holdout": None}, "no shared held-out"),
        ({"task_type": "binary", "classes": [0, 1]}, {"task": "binary", "classes": [0, 2]},
         "different sets of classes"),
    ],
)  # fmt: skip
def test_a_comparison_that_cannot_be_made_says_why(trained, meta_over, outcome_over, reason):
    outcome = dataclasses.replace(trained, **outcome_over)
    out = compare_to_champion(outcome, trained.model, meta_of(trained, **meta_over), REF)
    assert out["status"] == "not_comparable" and reason in out["reason"]
    assert out["champion"] == REF


def test_a_champion_that_cannot_score_is_reported_not_raised(trained):
    class Broken:
        def predict(self, X):
            raise RuntimeError("boom")

    out = compare_to_champion(trained, Broken(), meta_of(trained), REF)
    assert out["status"] == "not_comparable" and "RuntimeError" in out["reason"]
    assert "boom" not in out["reason"]  # no internals leak into a stored message
