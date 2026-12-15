"""Model versions: registration from finished runs, the promotion gate, champion/challenger,
rollback, the one-production rule, and tenant isolation.

Finished runs are fabricated (a done job, its experiment and a stored file) so these tests
cover the registry rules without training anything; test_versions_e2e.py trains for real.
"""

import io

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from studio.api.main import create_app
from studio.storage.keys import attempt_prefix, new_id
from studio.versions import ModelVersionRepo, default_model_name, valid_model_name
from tests.conftest import Tenant, make_tenant
from tests.test_train import make_df

NIL = "0" * 32


class Env:
    def __init__(self, app, dsn, store, auth):
        self.app, self.dsn, self.store, self.auth = app, dsn, store, auth
        self.acme = make_tenant(auth, "acme")
        self.globex = make_tenant(auth, "globex")
        self.admin = TestClient(app, headers=self.acme.h)
        self.other = TestClient(app, headers=self.globex.h)
        r = self.admin.post("/users", json={"email": "m@acme.example.com", "role": "member"})
        self.member = TestClient(app, headers=Tenant.headers(r.json()["api_key"]))
        self.repo = ModelVersionRepo(dsn)
        self.jobs = 0

    def fake(
        self, *, name=None, tenant="acme", gate=True, comparison=None, target="spend",
        task="regression", dataset_id=None, model_id=None,
    ) -> str:  # fmt: skip
        """A finished training run that has not been registered yet. Returns its model id."""
        model_id = model_id or new_id()
        self.jobs += 1
        payload = {"model_id": model_id, "dataset_id": dataset_id or NIL, "target": target}
        if name:
            payload["model_name"] = name
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            job_id = conn.execute(
                "INSERT INTO jobs (task_name, payload, status, attempts, tenant_id, finished_at) "
                "VALUES ('train', %s, 'done', 1, %s, now()) RETURNING id",
                (Jsonb(payload), tenant),
            ).fetchone()[0]
            prefix = attempt_prefix(tenant, job_id, 1)
            self.store.put(f"{prefix}/model.joblib", f"model {model_id}".encode())
            self.store.put(f"{prefix}/meta.json", b"{}")
            conn.execute("UPDATE jobs SET output_key = %s WHERE id = %s", (prefix, job_id))
            spec = {"task": task, "target": target}
            conn.execute(
                "INSERT INTO experiments (tenant_id, job_id, attempt, model_id, dataset_id, "
                "output_key, task, primary_metric, seed, task_spec, split, feature_config, "
                "selection, segments, test_metrics, baseline_test_metrics, gate, winner, "
                "gate_passed, comparison) VALUES (%s,%s,1,%s,%s,%s,%s,'mae',42,%s,%s,%s,%s,%s,"
                "%s,%s,%s,'lightgbm',%s,%s)",
                (
                    tenant, job_id, model_id, dataset_id or NIL, prefix, task, Jsonb(spec),
                    Jsonb({"n_train": 80, "n_test": 20}), Jsonb({"numeric": ["age"]}),
                    Jsonb({}), Jsonb([]), Jsonb({"mae": 10.0}), Jsonb({"mae": 30.0}),
                    Jsonb({"passed": gate, "checks": []}), gate,
                    Jsonb(comparison) if comparison else None,
                ),
            )  # fmt: skip
        return model_id

    def models(self, client=None, name=None):
        client = client or self.admin
        client.get("/models")  # registers anything finished
        return client.get(f"/models/{name}/versions").json()["versions"]

    def status(self, name, client=None) -> dict[int, str]:
        return {v["version"]: v["status"] for v in self.models(client, name)}


@pytest.fixture
def env(clean_db, storage_root, store, auth):
    return Env(create_app(storage_root, clean_db), clean_db, store, auth)


def beats(champion_id: str, delta=0.5) -> dict:
    return {
        "status": "compared", "metric": "mae", "higher_is_better": False, "n_test": 20,
        "champion": {"model_id": champion_id, "version": 1, "score": 10.0},
        "challenger": {"score": 10.0 - delta}, "delta": delta,
    }  # fmt: skip


def promote(env, name, v, client=None, **body):
    return (client or env.admin).post(f"/models/{name}/versions/{v}/promote", json=body)


# ---- registering ---------------------------------------------------------------------


def test_a_finished_run_becomes_version_1_and_serves_when_it_passed_its_gate(env):
    env.fake(name="spend-model")
    assert env.status("spend-model") == {1: "production"}
    v = env.models(name="spend-model")[0]
    assert v["gate_passed"] is True and v["promoted_at"] is not None
    assert v["metrics"]["test"] == {"mae": 10.0} and v["metrics"]["baseline"] == {"mae": 30.0}
    assert v["artifact_sha256"] and v["artifact_key"].endswith("/model.joblib")


def test_models_trained_before_versions_existed_are_registered_under_a_default_name(env):
    mid = env.fake(name=None, target="Total Spend")  # no model_name in the job: an old job
    listing = env.admin.get("/models").json()["models"]
    assert [m["name"] for m in listing] == ["total-spend-regression"]
    assert listing[0]["production_version"] == 1 and listing[0]["versions"] == 1
    assert env.models(name="total-spend-regression")[0]["model_id"] == mid


def test_later_versions_wait_as_candidates_and_a_failed_gate_is_rejected(env):
    env.fake(name="m")
    env.fake(name="m")
    env.fake(name="m", gate=False)
    assert env.status("m") == {1: "production", 2: "candidate", 3: "rejected"}
    listing = env.admin.get("/models").json()["models"][0]
    assert (listing["latest_version"], listing["production_version"], listing["candidates"]) == (
        3, 1, 1,
    )  # fmt: skip


def test_a_model_that_never_passed_has_nothing_in_production(env):
    env.fake(name="m", gate=False)
    assert env.status("m") == {1: "rejected"}
    assert env.admin.get("/models").json()["models"][0]["production_version"] is None


def test_registering_twice_does_not_duplicate_and_versions_count_up(env):
    env.fake(name="m")
    assert env.repo.sync("acme") == 1 and env.repo.sync("acme") == 0
    env.fake(name="m")
    assert env.repo.sync("acme") == 1
    assert sorted(env.status("m")) == [1, 2]


def test_a_run_whose_goal_differs_does_not_join_another_models_history(env):
    env.fake(name="m", target="spend")
    env.fake(name="m", target="age")  # raced past the API check: kept, under its own name
    names = {m["name"] for m in env.admin.get("/models").json()["models"]}
    assert "m" in names and len(names) == 2


def test_default_names_and_name_rules():
    assert default_model_name({"task": "binary", "target": "Churned?"}) == "churned-classification"
    assert default_model_name({"task": "forecast", "target": "sales"}) == "sales-forecast"
    recipe = {"task": "binary", "label_recipe": {"id": "inactivity_churn"}}
    assert default_model_name(recipe) == "inactivity_churn-classification".replace("_", "-")
    assert valid_model_name("spend-model.v2") and not valid_model_name("Spend")
    assert not valid_model_name("a" * 64) and not valid_model_name("0123456789abcdef" * 2)
    assert not valid_model_name("-x") and not valid_model_name("")
    assert not valid_model_name("x\n") and not valid_model_name(("0123456789abcdef" * 2) + "\n")


# ---- promotion -----------------------------------------------------------------------


def test_a_better_challenger_replaces_the_champion_which_is_archived_not_deleted(env):
    champ = env.fake(name="m")
    env.fake(name="m", comparison=beats(champ))
    r = promote(env, "m", 2)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "production" and r.json()["version"] == 2
    assert env.status("m") == {1: "archived", 2: "production"}
    assert env.admin.get("/models/m/versions/1").json()["artifact_key"]  # still loadable
    ev = env.admin.get("/models/m/history").json()["events"]
    assert (ev[0]["action"], ev[0]["version"], ev[0]["from_version"]) == ("promote", 2, 1)
    assert ev[0]["actor"] and ev[0]["forced"] is False


def test_a_challenger_that_is_worse_on_the_same_rows_is_refused(env):
    champ = env.fake(name="m")
    env.fake(name="m", comparison=beats(champ, delta=-0.2))
    r = promote(env, "m", 2)
    assert r.status_code == 409 and r.json()["code"] == "challenger_not_better"
    assert r.json()["forceable"] is True
    assert env.status("m") == {1: "production", 2: "candidate"}


def test_a_challenger_never_compared_to_the_current_champion_needs_an_override(env):
    env.fake(name="m")
    env.fake(name="m")  # no comparison at all
    r = promote(env, "m", 2)
    assert r.status_code == 409 and r.json()["code"] == "comparison_required"
    assert env.status("m") == {1: "production", 2: "candidate"}


def test_a_comparison_made_against_a_model_that_is_no_longer_in_production_is_stale(env):
    old = env.fake(name="m")
    env.fake(name="m", comparison=beats(old))
    env.fake(name="m", comparison=beats(old))
    assert promote(env, "m", 2).status_code == 200  # v2 beat v1 and took over
    r = promote(env, "m", 3)  # v3's comparison was against v1, not the current v2
    assert r.status_code == 409 and r.json()["code"] == "comparison_required"


def test_a_comparison_that_could_not_be_made_says_why_and_needs_an_override(env):
    champ = env.fake(name="m")
    unscored = {"status": "not_comparable", "reason": "forecast models are not compared",
                "champion": {"model_id": champ, "version": 1}}  # fmt: skip
    env.fake(name="m", comparison=unscored)
    r = promote(env, "m", 2)
    assert r.json()["code"] == "comparison_required" and "forecast models" in r.json()["detail"]


def test_an_admin_can_override_the_comparison_with_a_reason_and_it_is_recorded(env):
    env.fake(name="m")
    env.fake(name="m")
    assert promote(env, "m", 2, force=True).json()["code"] == "reason_required"
    assert promote(env, "m", 2, force=True, reason="  ").json()["code"] == "reason_required"
    r = promote(env, "m", 2, force=True, reason="new data is the only data we trust now")
    assert r.status_code == 200 and r.json()["version"] == 2
    ev = env.admin.get("/models/m/history").json()["events"][0]
    assert ev["forced"] is True and "only data we trust" in ev["reason"]


def test_a_failed_gate_cannot_be_promoted_even_with_force(env):
    env.fake(name="m")
    env.fake(name="m", gate=False)
    for body in ({}, {"force": True, "reason": "please"}):
        r = promote(env, "m", 2, **body)
        assert r.status_code == 409 and r.json()["code"] == "gate_failed"
        assert r.json()["forceable"] is False
    assert env.status("m") == {1: "production", 2: "rejected"}


def test_only_a_candidate_can_be_promoted(env):
    c = env.fake(name="m")
    env.fake(name="m", comparison=beats(c))
    assert promote(env, "m", 1).json()["code"] == "already_production"
    assert promote(env, "m", 2).status_code == 200
    assert promote(env, "m", 1).json()["code"] == "archived"  # coming back is a rollback


def test_a_first_candidate_with_no_production_needs_no_comparison(env):
    # every earlier version failed its gate, so nothing is serving and there is nothing to beat
    env.fake(name="m", gate=False)
    env.fake(name="m")
    assert env.status("m") == {1: "rejected", 2: "production"}


def test_members_can_read_but_not_change_what_serves(env):
    env.fake(name="m")
    env.fake(name="m")
    assert env.member.get("/models").status_code == 200
    assert env.member.get("/models/m/versions").status_code == 200
    assert env.member.get("/models/m/history").status_code == 200
    assert promote(env, "m", 2, client=env.member).status_code == 403
    assert env.member.post("/models/m/rollback", json={}).status_code == 403
    assert env.status("m") == {1: "production", 2: "candidate"}


def test_the_threshold_for_improvement_is_configurable(env, monkeypatch, clean_db, storage_root):
    monkeypatch.setenv("STUDIO_PROMOTION_MIN_IMPROVEMENT", "1.0")  # read when the app is created
    strict = TestClient(create_app(storage_root, clean_db), headers=env.acme.h)
    champ = env.fake(name="m")
    env.fake(name="m", comparison=beats(champ, delta=0.5))
    assert promote(env, "m", 2, client=strict).json()["code"] == "challenger_not_better"
    assert promote(env, "m", 2).status_code == 200  # the default threshold (0) lets it through


def test_a_model_file_that_no_longer_matches_its_record_is_never_promoted(env, storage_root):
    c = env.fake(name="m")
    env.fake(name="m", comparison=beats(c))
    path = next(storage_root.rglob("model.joblib"))  # corrupt v1's file; v2's is checked below
    v2 = env.models(name="m")[0]
    (storage_root / v2["artifact_key"]).write_bytes(b"tampered")
    assert path.exists()
    r = promote(env, "m", 2)
    assert r.status_code == 500 and "integrity" in r.json()["detail"]
    assert env.status("m") == {1: "production", 2: "candidate"}


# ---- rollback ------------------------------------------------------------------------


def test_rollback_restores_the_version_it_replaced_and_can_be_undone(env):
    c = env.fake(name="m")
    env.fake(name="m", comparison=beats(c))
    promote(env, "m", 2)
    r = env.admin.post("/models/m/rollback", json={"reason": "errors went up"})
    assert r.status_code == 200 and r.json()["version"] == 1
    assert env.status("m") == {1: "production", 2: "archived"}
    ev = env.admin.get("/models/m/history").json()["events"][0]
    assert (ev["action"], ev["version"], ev["from_version"]) == ("rollback", 1, 2)
    assert ev["reason"] == "errors went up"
    # a second rollback goes forward again: it undoes the first
    assert env.admin.post("/models/m/rollback").json()["version"] == 2
    assert env.status("m") == {1: "archived", 2: "production"}


def test_rollback_to_a_chosen_archived_version(env):
    c = env.fake(name="m")
    env.fake(name="m", comparison=beats(c))
    promote(env, "m", 2)
    env.fake(name="m", comparison=beats(env.models(name="m")[1]["model_id"]) | {
        "champion": {"model_id": env.models(name="m")[0]["model_id"], "version": 2, "score": 9.0}
    })  # fmt: skip
    assert promote(env, "m", 3).status_code == 200
    assert env.status("m") == {1: "archived", 2: "archived", 3: "production"}
    assert env.admin.post("/models/m/rollback", json={"to_version": 1}).json()["version"] == 1
    assert env.status("m") == {1: "production", 2: "archived", 3: "archived"}


def test_rollback_has_clear_errors(env):
    env.fake(name="m")
    c = env.fake(name="m")
    assert env.admin.post("/models/m/rollback").json()["code"] == "no_previous"
    r = env.admin.post("/models/m/rollback", json={"to_version": 2})
    assert r.json()["code"] == "not_archived"  # v2 was never in production
    assert env.admin.post("/models/m/rollback", json={"to_version": 1}).json()["code"] == (
        "already_production"
    )
    assert env.admin.post("/models/m/rollback", json={"to_version": 9}).status_code == 404
    assert env.admin.post("/models/m/rollback", json={"to_version": 0}).status_code == 422
    assert c and env.status("m") == {1: "production", 2: "candidate"}


def test_rollback_with_nothing_in_production_is_a_conflict(env):
    env.fake(name="m", gate=False)
    r = env.admin.post("/models/m/rollback")
    assert r.status_code == 409 and r.json()["code"] == "no_production"


# ---- the database enforces the one-production rule ------------------------------------


def test_the_database_itself_allows_one_production_version_per_name(env):
    env.fake(name="m")
    env.fake(name="m")
    env.repo.sync("acme")
    with psycopg.connect(env.dsn, autocommit=True) as conn:
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(
                "UPDATE model_versions SET status = 'production', promoted_at = now() "
                "WHERE model_name = 'm' AND version = 2"
            )
        env.fake(name="m", gate=False)
        env.repo.sync("acme")
        with pytest.raises(psycopg.errors.CheckViolation):  # a rejected model can't serve
            conn.execute("UPDATE model_versions SET status = 'production' WHERE version = 3")


def test_two_names_can_each_have_a_production_version(env):
    env.fake(name="a")
    env.fake(name="b")
    assert env.status("a") == {1: "production"} and env.status("b") == {1: "production"}


# ---- naming at train time ------------------------------------------------------------


def upload(client, df=None) -> dict:
    data = (df if df is not None else make_df()).to_csv(index=False).encode()
    r = client.post("/datasets", files={"file": ("d.csv", io.BytesIO(data), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()


def train(client, ds, **extra):
    body = {"dataset_id": ds["dataset_id"], "target": "spend", "task": "regression", **extra}
    return client.post("/models/train", json=body)


def payload_of(env, job_id) -> dict:
    with psycopg.connect(env.dsn) as conn:
        return conn.execute("SELECT payload FROM jobs WHERE id = %s", (job_id,)).fetchone()[0]


def test_training_without_a_name_uses_the_target_and_kind_of_task(env):
    r = train(env.admin, upload(env.admin))
    assert r.status_code == 202 and r.json()["model_name"] == "spend-regression"
    assert payload_of(env, r.json()["job_id"])["model_name"] == "spend-regression"
    assert "champion_model_id" not in payload_of(env, r.json()["job_id"])


def test_a_new_run_of_a_model_with_a_champion_carries_the_champion_into_the_job(env):
    ds = upload(env.admin)
    champ = env.fake(name="spend-model", dataset_id=ds["dataset_id"])
    r = train(env.admin, ds, model_name="spend-model")
    p = payload_of(env, r.json()["job_id"])
    assert (p["champion_model_id"], p["champion_version"]) == (champ, 1)


def test_a_name_is_for_one_goal_only(env):
    ds = upload(env.admin)
    env.fake(name="spend-model", target="spend")
    r = env.admin.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": "big", "task": "classification",
              "model_name": "spend-model"},
    )  # fmt: skip
    assert r.status_code == 409 and r.json()["code"] == "model_name_in_use"
    assert train(env.admin, ds, model_name="spend-model").status_code == 202  # same goal: fine


@pytest.mark.parametrize("bad", ["Spend Model", "../x", "0123456789abcdef0123456789abcdef", "-a"])
def test_bad_model_names_are_rejected(env, bad):
    r = train(env.admin, upload(env.admin), model_name=bad)
    assert r.status_code == 422


def test_an_intent_trained_model_gets_a_name_too(env):
    ds = upload(env.admin)
    spec = {"task": "regression", "target": "spend"}
    r = env.admin.post("/models/train", json={"dataset_id": ds["dataset_id"], "task_spec": spec})
    assert r.json()["model_name"] == "spend-regression"


# ---- isolation -----------------------------------------------------------------------


def test_another_tenant_sees_none_of_it(env):
    c = env.fake(name="m")
    env.fake(name="m", comparison=beats(c))
    o = env.other
    assert o.get("/models").json() == {"models": []}
    for method, path in [
        ("GET", "/models/m/versions"), ("GET", "/models/m/versions/1"),
        ("GET", "/models/m/history"), ("GET", "/models/m"),
        ("POST", "/models/m/versions/2/promote"), ("POST", "/models/m/rollback"),
        ("GET", "/models/m/retrain-check"), ("POST", "/models/m/retrain"),
        ("POST", "/models/m/predict"),
    ]:  # fmt: skip
        body = {"rows": [{"age": 1}]} if path.endswith("predict") else {}
        r = o.request(method, path, json=body) if method == "POST" else o.get(path)
        assert r.status_code in (404, 403), (path, r.status_code)
        if r.status_code == 404:
            ghost = o.request(method, path.replace("/models/m", "/models/nope", 1), **(
                {"json": body} if method == "POST" else {}))  # fmt: skip
            said = ghost.json()["detail"]  # the message may echo the name that was asked for
            assert (r.status_code, r.json()["detail"]) == (404, said.replace("nope", "m")), path
    assert env.status("m") == {1: "production", 2: "candidate"}  # untouched


def test_the_same_name_in_two_tenants_is_two_separate_models(env):
    env.fake(name="m", tenant="acme")
    env.fake(name="m", tenant="globex")
    env.fake(name="m", tenant="globex")
    assert env.status("m", env.admin) == {1: "production"}
    assert env.status("m", env.other) == {1: "production", 2: "candidate"}
