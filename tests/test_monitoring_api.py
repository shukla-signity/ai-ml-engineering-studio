"""Phase 5E through the API with real training: what a prediction returns, what gets logged,
outcomes ("actuals"), the monitor job, alerts, and the hand-off to the retraining check."""

import io

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from studio.monitoring import MonitoringRepo, schedule_monitoring
from studio.worker.queue import Queue
from tests.conftest import make_tenant
from tests.test_train import make_df
from tests.test_versions_e2e import run_jobs

NAME = "spend-model"


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setenv("STUDIO_QUALITY_ON_UPLOAD", "false")
    monkeypatch.setenv("STUDIO_MONITOR_MIN_ROWS", "100")


@pytest.fixture
def app(clean_db, storage_root):
    return create_app(storage_root, clean_db)


@pytest.fixture
def client(app, auth):
    return TestClient(app, headers=make_tenant(auth, "acme").h)


def train(client, queue, store, clean_db, target="spend", task="regression", name=NAME):
    csv = make_df(400, seed=1).to_csv(index=False).encode()
    ds = client.post("/datasets", files={"file": ("d.csv", io.BytesIO(csv), "text/csv")}).json()
    r = client.post(
        "/models/train",
        json={"dataset_id": ds["dataset_id"], "target": target, "task": task, "model_name": name},
    )
    assert r.status_code == 202, r.text
    run_jobs(queue, store, clean_db)
    return ds, r.json()["model_id"]


def rows(n, seed=0, age=None):
    r = np.random.default_rng(seed)
    return [
        {"age": int(age or r.integers(18, 70)), "city": str(r.choice(list("abc"))),
         "big": bool(r.integers(0, 2))}
        for _ in range(n)
    ]  # fmt: skip


def sql(dsn, query, *args):
    with psycopg.connect(dsn, autocommit=True) as conn:
        cur = conn.execute(query, args)
        return cur.fetchall() if cur.description else []


# ---- what a prediction returns ---------------------------------------------------------


def test_a_regression_prediction_has_an_interval_warnings_and_an_explanation(
    client, queue, store, clean_db
):
    _, model_id = train(client, queue, store, clean_db)
    body = {"rows": [{"age": 40, "city": "a"}, {"age": 500, "city": "zzz"}], "explain": True}
    r = client.post(f"/models/{NAME}/predict", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["predictions"] == [x["prediction"] for x in out["results"]]  # old shape intact
    for res in out["results"]:
        iv = res["interval"]
        assert iv["lower"] <= res["prediction"] <= iv["upper"] and iv["coverage"] == 0.9
        assert res["prediction_id"] > 0
    assert out["uncertainty"]["status"] == "applied"

    codes = {(w["code"], w["row"], w["column"]) for w in out["warnings"]}
    assert ("out_of_range", 1, "age") in codes and ("unseen_category", 1, "city") in codes

    assert out["explanation"]["status"] == "available"
    top = out["results"][0]["explanation"]["top"]
    assert top[0]["feature"] in ("age", "city") and "base" in out["results"][0]["explanation"]


def test_a_classification_prediction_has_calibrated_probabilities(client, queue, store, clean_db):
    _, model_id = train(client, queue, store, clean_db, target="big", task="classification")
    r = client.post(f"/models/{model_id}/predict", json={"rows": rows(5)}).json()
    for res in r["results"]:
        p = res["probabilities"]
        assert set(p) == {"False", "True"} and sum(p.values()) == pytest.approx(1.0)
        assert "interval" not in res
    assert r["calibration"]["status"] in ("applied", "not_needed")
    # asking for a missing input is allowed, and said out loud
    r = client.post(f"/models/{model_id}/predict", json={"rows": [{"age": 30}]}).json()
    assert any(w["code"] == "missing_feature" and "city" in w["message"] for w in r["warnings"])


def test_the_model_card_is_served_by_name_and_id(client, queue, store, clean_db):
    _, model_id = train(client, queue, store, clean_db)
    by_name = client.get(f"/models/{NAME}/card").json()
    by_id = client.get(f"/models/{model_id}/card").json()
    assert by_name["card"] == by_id["card"] and by_name["version"] == 1
    assert by_name["card"]["importances"]["features"][0]["feature"] == "age"
    assert by_name["uncertainty"]["status"] == "applied" and by_name["gate"]["passed"]
    assert by_name["card"]["limitations"]


def test_a_model_trained_before_5e_still_predicts_and_says_what_it_lacks(
    client, queue, store, clean_db
):
    _, model_id = train(client, queue, store, clean_db)
    prefix = next(k for k in store.backend.list_keys("tenants/acme") if k.endswith("/card.json"))
    base = prefix.removesuffix("/card.json")
    for f in ("card.json", "uncertainty.json", "reference.json"):
        store.delete(f"{base}/{f}")
    r = client.post(f"/models/{model_id}/predict", json={"rows": rows(2), "explain": True})
    assert r.status_code == 200
    out = r.json()
    assert out["uncertainty"]["status"] == "unavailable" and "interval" not in out["results"][0]
    assert out["warnings"] == [] and out["predictions"]
    assert client.get(f"/models/{model_id}/card").status_code == 404


# ---- the log and the actuals --------------------------------------------------------------


def test_predictions_are_logged_and_can_be_sampled_out(
    client, queue, store, clean_db, storage_root, monkeypatch
):
    _, model_id = train(client, queue, store, clean_db)
    client.post(f"/models/{NAME}/predict", json={"rows": rows(3)})
    n = sql(clean_db, "SELECT count(*) FROM prediction_log WHERE model_id = %s", model_id)[0][0]
    assert n == 3
    feats = sql(clean_db, "SELECT features FROM prediction_log ORDER BY id LIMIT 1")[0][0]
    assert {"age", "city"} <= set(feats)  # every model input is logged, sent or not

    monkeypatch.setenv("STUDIO_PREDICTION_LOG_SAMPLE_RATE", "0")
    quiet = TestClient(create_app(storage_root, clean_db), headers=client.headers)
    r = quiet.post(f"/models/{NAME}/predict", json={"rows": rows(3)}).json()
    assert [x["prediction_id"] for x in r["results"]] == [None] * 3
    assert sql(clean_db, "SELECT count(*) FROM prediction_log")[0][0] == 3


def test_actuals_attach_to_logged_predictions_and_only_to_the_tenants_own(
    client, app, auth, queue, store, clean_db
):
    _, model_id = train(client, queue, store, clean_db)
    r = client.post(f"/models/{NAME}/predict", json={"rows": rows(2)}).json()
    ids = [x["prediction_id"] for x in r["results"]]

    ok = client.post(
        f"/models/{NAME}/actuals",
        json={"actuals": [{"prediction_id": ids[0], "actual": 123.5},
                          {"prediction_id": 99999, "actual": 1}]},
    ).json()  # fmt: skip
    assert ok == {"model_id": model_id, "recorded": 1, "unknown_prediction_ids": [99999]}
    again = client.post(
        f"/models/{NAME}/actuals", json={"actuals": [{"prediction_id": ids[0], "actual": 200}]}
    ).json()
    assert again["recorded"] == 1  # sending it again replaces it
    assert sql(clean_db, "SELECT actual FROM prediction_actuals")[0][0] == 200.0

    bad = client.post(
        f"/models/{NAME}/actuals", json={"actuals": [{"prediction_id": ids[0], "actual": "lots"}]}
    )
    assert bad.status_code == 422

    # another tenant, with its own model of the same name, cannot attach outcomes to acme's rows
    other = TestClient(app, headers=make_tenant(auth, "globex").h)
    train(other, queue, store, clean_db)
    stolen = other.post(
        f"/models/{NAME}/actuals", json={"actuals": [{"prediction_id": ids[1], "actual": 5}]}
    ).json()
    assert stolen["recorded"] == 0 and stolen["unknown_prediction_ids"] == [ids[1]]
    assert sql(clean_db, "SELECT count(*) FROM prediction_actuals")[0][0] == 1


def test_classification_actuals_must_be_one_of_the_classes(client, queue, store, clean_db):
    _, model_id = train(client, queue, store, clean_db, target="big", task="classification")
    pid = client.post(f"/models/{model_id}/predict", json={"rows": rows(1)}).json()["results"][0][
        "prediction_id"
    ]
    post = lambda v: client.post(  # noqa: E731
        f"/models/{model_id}/actuals", json={"actuals": [{"prediction_id": pid, "actual": v}]}
    )
    assert post("maybe").status_code == 422
    assert post("True").json()["recorded"] == 1 and post(False).json()["recorded"] == 1


# ---- the monitor, alerts, and the retraining hand-off ------------------------------------------


def monitor_now(client, queue, store, clean_db):
    r = client.post(f"/models/{NAME}/monitor")
    assert r.status_code == 202, r.text
    run_jobs(queue, store, clean_db)
    return client.get(f"/models/{NAME}/monitoring").json()


def test_too_little_traffic_is_reported_and_leaves_alerts_alone(client, queue, store, clean_db):
    train(client, queue, store, clean_db)
    client.post(f"/models/{NAME}/predict", json={"rows": rows(10)})
    mon = monitor_now(client, queue, store, clean_db)
    assert mon["latest_run"]["status"] == "insufficient_data" and mon["logged"] == 10
    assert mon["latest_run"]["report"]["needed"] == 100
    assert client.get(f"/models/{NAME}/alerts").json()["alerts"] == []
    check = client.get(f"/models/{NAME}/retrain-check").json()["decision"]
    drift = next(c for c in check["checks"] if c["id"] == "drift")
    assert drift["triggered"] is False and "not monitored" in drift["message"]


def test_drift_raises_an_alert_that_feeds_the_retrain_check_and_clears_when_data_recovers(
    client, queue, store, clean_db
):
    train(client, queue, store, clean_db)
    client.post(f"/models/{NAME}/predict", json={"rows": rows(200, seed=1)})
    calm = monitor_now(client, queue, store, clean_db)
    assert calm["latest_run"]["status"] == "ok" and calm["latest_run"]["drift"] is False
    assert client.get(f"/models/{NAME}/alerts").json()["alerts"] == []

    # a new population: much older customers
    for i in range(3):
        client.post(f"/models/{NAME}/predict", json={"rows": rows(100, seed=10 + i, age=150)})
    hot = monitor_now(client, queue, store, clean_db)
    assert hot["latest_run"]["drift"] is True and hot["open_alerts"] >= 2
    alerts = client.get(f"/models/{NAME}/alerts").json()["alerts"]
    kinds = {(a["kind"], a["key"]): a["severity"] for a in alerts}
    assert kinds[("drift", "age")] == "critical" and ("retrain_recommended", "") in kinds
    assert len(client.get("/alerts").json()["alerts"]) == len(alerts)

    # the monitor feeds the retraining decision; nothing retrains by itself
    check = client.get(f"/models/{NAME}/retrain-check").json()["decision"]
    assert check["retrain"] is True and check["summary"] == "drift was detected in live inputs"
    assert sql(clean_db, "SELECT count(*) FROM jobs WHERE task_name = 'train'")[0][0] == 1

    # running it again refreshes the same alerts instead of adding duplicates
    monitor_now(client, queue, store, clean_db)
    assert len(client.get(f"/models/{NAME}/alerts").json()["alerts"]) == len(alerts)

    # a person acknowledges one; the alert stays until the data recovers
    drift_id = next(a["alert_id"] for a in alerts if a["kind"] == "drift")
    ack = client.post(f"/models/{NAME}/alerts/{drift_id}/acknowledge")
    assert ack.status_code == 200 and ack.json()["status"] == "acknowledged"
    assert client.post(f"/models/{NAME}/alerts/{drift_id}/acknowledge").status_code == 409
    assert client.post(f"/models/{NAME}/alerts/999999/acknowledge").status_code == 404

    sql(clean_db, "DELETE FROM prediction_log WHERE (features->>'age')::int > 100")
    sql(clean_db, "INSERT INTO prediction_log (tenant_id, model_id, features, prediction) "
        "SELECT tenant_id, model_id, features, prediction FROM prediction_log")  # fmt: skip
    healed = monitor_now(client, queue, store, clean_db)
    assert healed["latest_run"]["drift"] is False and healed["open_alerts"] == 0
    assert client.get(f"/models/{NAME}/alerts").json()["alerts"] == []
    resolved = client.get(f"/models/{NAME}/alerts?status=resolved").json()["alerts"]
    assert len(resolved) == len(alerts) and all(a["resolved_at"] for a in resolved)


def test_live_error_from_actuals_raises_a_performance_alert(client, queue, store, clean_db):
    train(client, queue, store, clean_db)
    r = client.post(f"/models/{NAME}/predict", json={"rows": rows(150, seed=4)}).json()
    # the real outcomes are far from what the model said
    items = [{"prediction_id": x["prediction_id"], "actual": x["prediction"] + 800.0}
             for x in r["results"][:60]]  # fmt: skip
    assert client.post(f"/models/{NAME}/actuals", json={"actuals": items}).json()["recorded"] == 60
    mon = monitor_now(client, queue, store, clean_db)
    perf = mon["latest_run"]["report"]["performance"]
    assert perf["metric"] == "mae" and perf["level"] == "high" and perf["n"] == 60
    kinds = {a["kind"] for a in client.get(f"/models/{NAME}/alerts").json()["alerts"]}
    assert {"performance", "retrain_recommended"} <= kinds


def test_a_monitor_run_cannot_be_started_twice_and_only_for_the_production_version(
    client, queue, store, clean_db
):
    train(client, queue, store, clean_db)
    assert client.post(f"/models/{NAME}/monitor").status_code == 202
    assert client.post(f"/models/{NAME}/monitor").status_code == 409
    assert client.post("/models/no-such-model/monitor").status_code == 404


# ---- the scheduler ------------------------------------------------------------------------------


def test_the_scheduler_queues_one_job_for_a_busy_model_and_prunes_old_rows(
    client, queue, store, clean_db
):
    train(client, queue, store, clean_db)
    settings = type("S", (), {"prediction_log_retention_days": 30.0, "monitor_window_days": 7.0,
                              "monitor_min_rows": 100})()  # fmt: skip
    repo = MonitoringRepo(clean_db)
    assert schedule_monitoring(repo, Queue(clean_db), settings) == []  # no traffic: nothing due
    client.post(f"/models/{NAME}/predict", json={"rows": rows(120)})
    assert schedule_monitoring(repo, Queue(clean_db), settings) == [("acme", NAME)]
    assert schedule_monitoring(repo, Queue(clean_db), settings) == []  # already queued
    jobs = sql(clean_db, "SELECT payload->>'model_name' FROM jobs WHERE task_name = 'monitor'")
    assert jobs == [(NAME,)]

    run_jobs(queue, store, clean_db)
    assert schedule_monitoring(repo, Queue(clean_db), settings) == []  # nothing new since the run

    sql(clean_db, "UPDATE prediction_log SET created_at = now() - interval '40 days' "
        "WHERE id <= 50")  # fmt: skip
    pid = sql(clean_db, "SELECT min(id) FROM prediction_log")[0][0]
    sql(clean_db, "INSERT INTO prediction_actuals (prediction_id, tenant_id, actual) "
        "VALUES (%s, 'acme', '1')", pid)  # fmt: skip
    schedule_monitoring(repo, Queue(clean_db), settings)
    assert sql(clean_db, "SELECT count(*) FROM prediction_log")[0][0] == 70
    assert sql(clean_db, "SELECT count(*) FROM prediction_actuals")[0][0] == 0  # went with its row


# ---- forecasts ----------------------------------------------------------------------------


def test_a_forecast_has_per_step_bands_and_its_points_can_get_actuals(
    client, queue, store, clean_db
):
    import pandas as pd

    r = np.random.default_rng(8)
    days = pd.date_range("2024-01-01", periods=240, freq="D")
    df = pd.DataFrame({
        "day": days.strftime("%Y-%m-%d"),
        "units": 50 + 10 * np.sin(np.arange(240) * 2 * np.pi / 7) + r.normal(0, 1.5, 240),
    })  # fmt: skip
    csv = df.to_csv(index=False).encode()
    ds = client.post("/datasets", files={"file": ("s.csv", io.BytesIO(csv), "text/csv")}).json()
    assert client.post(f"/datasets/{ds['dataset_id']}/analyze", json={}).status_code == 202
    run_jobs(queue, store, clean_db)  # the quality report is what tells it 'day' is a date
    spec = {"task": "forecast", "target": "units", "time_column": "day", "horizon": 7, "freq": "D"}
    started = client.post(
        "/models/train", json={"dataset_id": ds["dataset_id"], "task_spec": spec, "model_name": "u"}
    )
    assert started.status_code == 202, started.text
    run_jobs(queue, store, clean_db)
    mid = started.json()["model_id"]  # by id: whether it passed its gate is not the point here

    out = client.post(f"/models/{mid}/predict", json={"rows": [{}]}).json()
    assert out["uncertainty"]["status"] == "applied"
    pts = out["forecast"]
    assert len(pts) == 7
    assert all(p["lower"] <= p["y"] <= p["upper"] and p["prediction_id"] for p in pts)
    widths = [p["upper"] - p["lower"] for p in pts]
    # never narrower further out (equal widths differ in the last digits: upper - lower)
    assert all(b >= a - 1e-9 for a, b in zip(widths, widths[1:], strict=False))
    got = client.post(
        f"/models/{mid}/actuals",
        json={"actuals": [{"prediction_id": pts[0]["prediction_id"], "actual": 51.0}]},
    ).json()
    assert got["recorded"] == 1
    card = client.get(f"/models/{mid}/card").json()["card"]
    assert card["importances"]["status"] == "unavailable" and card["limitations"]
