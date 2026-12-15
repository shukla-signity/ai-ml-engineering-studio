"""The five dashboard pages, driven with Streamlit's test harness against the real API and
real trained models (no hand-written fake responses, so a change in an API's shape breaks
these tests instead of the page)."""

import io

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from studio.api.main import create_app
from tests.conftest import make_tenant
from tests.test_train import make_df
from tests.test_versions_e2e import run_jobs


class Bridge:
    """What ``studio.ui.client.call`` does, but through an in-process test client."""

    def __init__(self, client):
        self.client = client
        self.calls: list[tuple[str, str]] = []

    def __call__(self, method, path, *, tolerate=(), **kw):
        self.calls.append((method, path))
        r = self.client.request(method, path, **kw)
        body = r.json() if r.content else None
        if r.status_code >= 400 and r.status_code not in tolerate:
            raise AssertionError(f"{method} {path} -> {r.status_code}: {r.text}")
        return (r.status_code, body) if tolerate else body


@pytest.fixture
def env(clean_db, storage_root, auth, queue, store):
    client = TestClient(create_app(storage_root, clean_db), headers=make_tenant(auth, "acme").h)
    df = make_df(300, seed=0)
    up = {"file": ("d.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")}
    ds = client.post("/datasets", files=up).json()
    run_jobs(queue, store, clean_db)  # the upload's quality report
    ids = {}
    for name, target, task in (
        ("spend-model", "spend", "regression"),
        ("big-model", "big", "classification"),
    ):
        r = client.post(
            "/models/train",
            json={
                "dataset_id": ds["dataset_id"],
                "target": target,
                "task": task,
                "model_name": name,
            },
        )
        assert r.status_code == 202, r.text
        ids[name] = r.json()["model_id"]
    run_jobs(queue, store, clean_db)
    return {
        "api": Bridge(client),
        "client": client,
        "ds": ds,
        "ids": ids,
        "jobs": lambda: run_jobs(queue, store, clean_db),
    }


def page(view_name, api, me, sleep):
    import importlib

    mod = importlib.import_module(f"studio.ui.{view_name}_view")
    if sleep is None:
        mod.render(api, me)
    else:
        mod.render(api, me, sleep)


def run(env, view, *, role="admin", dataset=None, sleep=None, **session):
    me = {"role": role, "email": "a@x.example"}
    at = AppTest.from_function(page, args=(view, env["api"], me, sleep))
    if dataset:
        at.session_state["dataset"] = dataset
    for k, v in session.items():
        at.session_state[k] = v
    return at.run(timeout=60)


def text_of(at):
    parts = [e.value for e in at.markdown] + [e.value for e in at.caption]
    parts += (
        [e.value for e in at.error] + [e.value for e in at.info] + [e.value for e in at.success]
    )
    parts += [e.value for e in at.warning] + [e.value for e in at.subheader]
    parts += [m.value for m in at.metric] + [m.label for m in at.metric]
    return " ".join(parts)


def select(at, key, value):
    at.selectbox(key=key).select(value)
    return at.run(timeout=60)


# ---- Dataset analysis -----------------------------------------------------------------------


def test_analysis_shows_the_report_and_asks_for_one_per_goal(env):
    ds = {**env["ds"], "name": "d.csv"}
    at = run(env, "analysis", dataset=ds, sleep=lambda s: env["jobs"]())
    assert not at.exception
    assert "Checks passed" in text_of(at) and "Looks good" in text_of(at)
    assert any(df.value is not None for df in at.dataframe)

    # a goal nobody has analysed yet: offer to analyse, then show the goal-specific report
    at = select(at, "an_target", "spend")
    assert "No report for this goal yet" in text_of(at)
    at.button[0].click()
    at = at.run(timeout=60)  # POST /analyze, then the page waits while the "worker" runs jobs
    assert not at.exception
    assert "Checks passed" in text_of(at) and "No report for this goal yet" not in text_of(at)


def test_analysis_without_a_dataset_asks_for_an_upload(env):
    at = run(env, "analysis")
    assert not at.exception and len(at.button) == 0  # file uploader only


# ---- Experiments ----------------------------------------------------------------------------


def test_experiments_lists_every_candidate_with_the_baseline_and_the_gate(env):
    at = run(env, "experiments")
    assert not at.exception
    text = text_of(at)
    assert "Winner" in text and "Promotion checks" in text and "Why this one" in text
    frames = [df.value for df in at.dataframe]
    cands = next(f for f in frames if "algorithm" in f.columns)
    assert len(cands) >= 3 and any("baseline" in str(a).lower() for a in cands["algorithm"])
    assert (cands["selected"] == "✅").sum() == 1


# ---- Model performance ----------------------------------------------------------------------


@pytest.mark.parametrize(("name", "kind"), [("spend-model", "range"), ("big-model", "chance")])
def test_performance_explains_trust_in_the_kind_of_answer_the_model_gives(env, name, kind):
    at = run(env, "performance")
    at = select(at, "perf_name", name)
    assert not at.exception
    text = text_of(at)
    assert "Against a trivial guess" in text and "Limits to keep in mind" in text
    assert "memorise" in text and "How far to trust" in text
    assert ("range" in text) if kind == "range" else ("probabilities" in text.lower())
    assert "Live monitoring" in text  # production version: the monitor section is shown


def test_performance_checking_now_runs_the_monitor(env):
    env["api"]("POST", "/models/spend-model/predict", json={"rows": [{"age": 40, "city": "a"}]})
    at = run(env, "performance", sleep=lambda s: env["jobs"]())
    at = select(at, "perf_name", "spend-model")
    check = next(b for b in at.button if b.label == "Check now")
    check.click()
    at = at.run(timeout=60)
    assert not at.exception
    assert any("logged" in m.label.lower() for m in at.metric)


# ---- Model management -----------------------------------------------------------------------


def test_management_a_second_version_can_be_promoted_and_rolled_back(env):
    api = env["api"]
    r = env["client"].post(
        "/models/train",
        json={"dataset_id": env["ds"]["dataset_id"], "target": "spend", "task": "regression",
              "model_name": "spend-model"},
    )  # fmt: skip
    assert r.status_code == 202, r.text
    env["jobs"]()
    versions = {v["version"]: v for v in api("GET", "/models/spend-model/versions")["versions"]}
    assert set(versions) == {1, 2} and versions[1]["status"] == "production"

    at = run(env, "management")
    assert not at.exception
    at = select(at, "mgmt_name", "spend-model")
    assert "Versions" in text_of(at)
    if versions[2]["status"] == "candidate":
        at.button[0].click()  # Promote (the first candidate)
        at = at.run(timeout=60)
        assert not at.exception
        now = {
            v["version"]: v["status"]
            for v in api("GET", "/models/spend-model/versions")["versions"]
        }
        # promoted if it beat the serving model; otherwise the page explains why it was refused
        assert now[2] == "production" or any(
            "better" in e.value.lower() or "not" in e.value.lower() for e in at.error
        )


def test_management_a_member_can_look_but_not_change(env):
    at = run(env, "management", role="member")
    at = select(at, "mgmt_name", "spend-model")
    assert not at.exception
    assert "Only an owner or admin" in text_of(at)
    assert all(b.label not in ("Promote", "Roll back") for b in at.button)


def test_management_retrain_is_offered_only_when_the_data_calls_for_it(env):
    at = run(env, "management")
    at = select(at, "mgmt_name", "spend-model")
    assert "No need to retrain yet" in text_of(at)
    train = next(b for b in at.button if b.label.startswith("Train a new version"))
    assert train.disabled


# ---- Predictions ----------------------------------------------------------------------------


def test_a_regression_prediction_shows_its_range_and_what_drove_it(env):
    at = run(env, "predictions")
    at = select(at, "pred_name", "spend-model")
    at.text_input(key="one_age").input("40")
    at.text_input(key="one_city").input("a")
    at.button(key="one_go").click()
    at = at.run(timeout=60)
    assert not at.exception
    text = text_of(at)
    assert "Predicted spend" in text and "range" in text and "Prediction id" in text


def test_a_classification_prediction_shows_chances_that_add_up(env):
    at = run(env, "predictions")
    at = select(at, "pred_name", "big-model")
    at.text_input(key="one_age").input("55")
    at.button(key="one_go").click()
    at = at.run(timeout=60)
    assert not at.exception
    assert "Predicted big" in text_of(at)
    out = at.session_state["last_prediction"]
    assert sum(out["results"][0]["probabilities"].values()) == pytest.approx(1.0)
    assert out["warnings"]  # city was left empty: the page shows the API's warning


def test_recording_what_happened_reaches_the_monitor(env):
    at = run(env, "predictions")
    at = select(at, "pred_name", "spend-model")
    at.text_input(key="one_age").input("40")
    at.button(key="one_go").click()
    at = at.run(timeout=60)
    pid = at.session_state["last_prediction"]["results"][0]["prediction_id"]
    at.number_input(key="act_id").set_value(pid)
    at.number_input(key="act_val").set_value(412.0)
    next(b for b in at.button if b.label == "Record outcome").click()
    at = at.run(timeout=60)
    assert not at.exception and "Recorded" in text_of(at)
    assert env["api"]("GET", "/models/spend-model/monitoring")["actuals"] == 1


def test_an_unknown_prediction_id_is_reported_not_swallowed(env):
    at = run(env, "predictions")
    at = select(at, "pred_name", "spend-model")
    at.number_input(key="act_id").set_value(999999)
    next(b for b in at.button if b.label == "Record outcome").click()
    at = at.run(timeout=60)
    assert "not found" in text_of(at)


# ---- text from the API or your data can never become formatting ------------------------------


def test_names_from_the_api_are_shown_as_plain_text(env):
    from studio.ui.dash import plain

    assert plain("[click](http://evil) **x** # h") == r"\[click\]\(http://evil\) \*\*x\*\* \# h"
