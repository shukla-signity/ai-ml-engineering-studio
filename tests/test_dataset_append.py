"""Appending rows to a dataset: same columns and types, no duplicate rows, a new dataset
version that points at the old one, and tenants stay apart."""

import io

import pandas as pd
import polars as pl
import psycopg
import pytest
from fastapi.testclient import TestClient

from studio.api.main import create_app
from studio.append import AppendRejected, combine, schema_differences
from tests.conftest import make_tenant

NIL = "0" * 32


def frame(**cols) -> pl.DataFrame:
    return pl.DataFrame(cols)


# ---- the pure part ----------------------------------------------------------------------


def test_new_rows_are_added_and_exact_duplicates_are_dropped_and_counted():
    old = frame(id=[1, 2, 3], x=[1.5, 2.5, None], c=["a", "b", None])
    new = frame(id=[3, 4, 5], x=[None, 4.5, 5.5], c=[None, "d", "e"])  # row 3 is identical
    out = combine(old, new)
    assert out.frame["id"].to_list() == [1, 2, 3, 4, 5]
    r = out.report
    assert (r["rows_in_file"], r["rows_added"], r["exact_duplicates"]) == (3, 2, 1)
    assert (r["rows_before"], r["rows_after"], r["overlap_pct"]) == (3, 5, 33.33)


def test_nulls_compare_equal_and_column_order_does_not_matter():
    old = frame(a=[1, None], b=["x", None])
    new = frame(b=[None, "y"], a=[None, 2])  # (None, None) is already there; (2, "y") is not
    out = combine(old, new)
    assert out.report["exact_duplicates"] == 1 and out.report["rows_added"] == 1
    assert out.frame.columns == ["a", "b"]  # the dataset's order, not the file's


def test_a_key_column_drops_rows_whose_key_exists_even_when_the_values_differ():
    old = frame(id=[1, 2], v=[10.0, 20.0])
    new = frame(id=[2, 3, None], v=[99.0, 30.0, 40.0])
    out = combine(old, new, key_column="id")
    assert out.report["key_conflicts"] == 1 and out.report["exact_duplicates"] == 0
    assert out.frame["id"].to_list() == [1, 2, 3, None]  # a null key is never a match
    assert out.frame.filter(pl.col("id") == 2)["v"].to_list() == [20.0]  # the stored row wins


def test_integers_and_floats_mix_and_become_float():
    out = combine(frame(n=[1, 2]), frame(n=[2.5, 3.0]))
    assert out.frame.schema["n"] == pl.Float64 and out.frame["n"].to_list() == [1.0, 2.0, 2.5, 3.0]
    # the same value written as 2 and as 2.0 is the same row
    assert combine(frame(n=[1.0, 2.0]), frame(n=[2, 3])).report["exact_duplicates"] == 1


def test_an_empty_column_in_the_file_fits_any_type():
    out = combine(frame(a=[1], b=["x"]), frame(a=[2], b=[None]))
    assert out.frame["b"].to_list() == ["x", None]


def test_schema_differences_name_every_problem():
    old = frame(a=[1], b=["x"], c=[1.0])
    new = frame(a=["text"], d=[1], c=[2.0])
    codes = {(d["column"], d["code"]) for d in schema_differences(old, new)}
    assert codes == {("a", "type_mismatch"), ("b", "missing_column"), ("d", "extra_column")}
    with pytest.raises(AppendRejected) as e:
        combine(old, new)
    assert e.value.code == "schema_mismatch" and len(e.value.details["differences"]) == 3


def test_nothing_new_is_an_error_not_an_empty_version():
    old = frame(a=[1, 2])
    with pytest.raises(AppendRejected) as e:
        combine(old, frame(a=[2, 1]))
    assert e.value.code == "nothing_to_append"
    assert e.value.details["overlap"]["overlap_pct"] == 100.0


def test_unknown_key_column_is_rejected():
    with pytest.raises(AppendRejected, match="key column"):
        combine(frame(a=[1]), frame(a=[2]), key_column="nope")


# ---- through the API --------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_upload_report(monkeypatch):
    monkeypatch.setenv("STUDIO_QUALITY_ON_UPLOAD", "false")


@pytest.fixture
def app(clean_db, storage_root):
    return create_app(storage_root, clean_db)


@pytest.fixture
def me(auth):
    return make_tenant(auth, "acme")


@pytest.fixture
def client(app, me):
    return TestClient(app, headers=me.h)


@pytest.fixture
def stranger(app, auth):
    return TestClient(app, headers=make_tenant(auth, "globex").h)


def csv(df: pd.DataFrame) -> dict:
    return {"file": ("more.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")}


def upload(client, df) -> dict:
    r = client.post("/datasets", files=csv(df))
    assert r.status_code == 201, r.text
    return r.json()


def base_df(n=10, start=0):
    ids = list(range(start, start + n))
    return pd.DataFrame({"id": ids, "x": [i * 1.5 for i in ids], "c": ["ab"[i % 2] for i in ids]})


def test_appending_creates_a_new_version_and_never_changes_the_old_one(client):
    v1 = upload(client, base_df(10))
    r = client.post(f"/datasets/{v1['dataset_id']}/append", files=csv(base_df(5, start=10)))
    assert r.status_code == 201, r.text
    v2 = r.json()
    assert v2["dataset_id"] != v1["dataset_id"]
    assert (v2["version"], v2["parent_id"], v2["rows"]) == (2, v1["dataset_id"], 15)
    assert v2["append"]["rows_added"] == 5 and v2["append"]["exact_duplicates"] == 0
    assert v2["name"] == v1["name"]
    old = client.get(f"/datasets/{v1['dataset_id']}").json()
    assert old["rows"] == 10 and old["sha256"] == v1["sha256"] and old["version"] == 1
    assert old["parent_id"] is None


def test_overlapping_rows_are_reported_and_only_new_rows_land(client):
    v1 = upload(client, base_df(10))
    r = client.post(f"/datasets/{v1['dataset_id']}/append", files=csv(base_df(10, start=6)))
    assert r.status_code == 201
    a = r.json()["append"]
    assert (a["rows_in_file"], a["exact_duplicates"], a["rows_added"]) == (10, 4, 6)
    assert r.json()["rows"] == 16


def test_a_file_with_nothing_new_is_refused_and_creates_nothing(client, clean_db):
    v1 = upload(client, base_df(10))
    r = client.post(f"/datasets/{v1['dataset_id']}/append", files=csv(base_df(10)))
    assert r.status_code == 409 and r.json()["code"] == "nothing_to_append"
    assert r.json()["overlap"]["overlap_pct"] == 100.0
    with psycopg.connect(clean_db) as conn:
        assert conn.execute("SELECT count(*) FROM datasets").fetchone()[0] == 1


def test_a_schema_mismatch_lists_the_differences(client):
    v1 = upload(client, base_df(10))
    bad = base_df(4, start=10).drop(columns="c").assign(extra=1)
    r = client.post(f"/datasets/{v1['dataset_id']}/append", files=csv(bad))
    assert r.status_code == 422 and r.json()["code"] == "schema_mismatch"
    got = {(d["column"], d["code"]) for d in r.json()["differences"]}
    assert got == {("c", "missing_column"), ("extra", "extra_column")}
    bad_type = base_df(4, start=10).assign(c=[1, 2, 3, 4])
    r = client.post(f"/datasets/{v1['dataset_id']}/append", files=csv(bad_type))
    assert r.json()["differences"][0]["code"] == "type_mismatch"


def test_key_column_dedup_over_the_api(client):
    v1 = upload(client, base_df(10))
    changed = base_df(3, start=8).assign(x=[999.0, 999.0, 999.0])  # ids 8, 9 exist; 10 is new
    r = client.post(
        f"/datasets/{v1['dataset_id']}/append", files=csv(changed), data={"key_column": "id"}
    )
    assert r.status_code == 201
    assert r.json()["append"]["key_conflicts"] == 2 and r.json()["append"]["rows_added"] == 1
    r = client.post(
        f"/datasets/{v1['dataset_id']}/append", files=csv(changed), data={"key_column": "nope"}
    )
    assert r.status_code == 422 and r.json()["code"] == "unknown_key_column"


def test_bad_files_are_a_clear_400(client):
    v1 = upload(client, base_df(10))
    junk = {"file": ("x.csv", io.BytesIO(b"\xff\xfe\x00bad"), "text/csv")}
    assert client.post(f"/datasets/{v1['dataset_id']}/append", files=junk).status_code == 400
    empty = {"file": ("x.csv", io.BytesIO(b""), "text/csv")}
    assert client.post(f"/datasets/{v1['dataset_id']}/append", files=empty).status_code == 400


def test_lineage_lists_every_version_back_to_the_first(client):
    v1 = upload(client, base_df(10))
    v2 = client.post(f"/datasets/{v1['dataset_id']}/append", files=csv(base_df(4, 10))).json()
    v3 = client.post(f"/datasets/{v2['dataset_id']}/append", files=csv(base_df(4, 14))).json()
    chain = client.get(f"/datasets/{v3['dataset_id']}/lineage").json()["versions"]
    assert [(c["version"], c["row_count"]) for c in chain] == [(3, 18), (2, 14), (1, 10)]
    assert [c["id"] for c in chain] == [v3["dataset_id"], v2["dataset_id"], v1["dataset_id"]]


def test_another_tenant_cannot_append_to_or_see_a_dataset(client, stranger):
    v1 = upload(client, base_df(10))
    ds = v1["dataset_id"]
    assert stranger.post(f"/datasets/{ds}/append", files=csv(base_df(4, 10))).status_code == 404
    assert stranger.get(f"/datasets/{ds}/lineage").status_code == 404
    ghost = stranger.post(f"/datasets/{NIL}/append", files=csv(base_df(4, 10)))
    assert ghost.status_code == 404
    # and the owner's dataset was not touched
    assert client.get(f"/datasets/{ds}").json()["rows"] == 10


def test_an_append_queues_the_quality_report_when_uploads_do(
    auth, storage_root, clean_db, monkeypatch
):
    monkeypatch.setenv("STUDIO_QUALITY_ON_UPLOAD", "true")  # read when the app is created
    client = TestClient(create_app(storage_root, clean_db), headers=make_tenant(auth, "acme").h)
    v1 = upload(client, base_df(10))
    v2 = client.post(f"/datasets/{v1['dataset_id']}/append", files=csv(base_df(4, 10))).json()
    with psycopg.connect(clean_db) as conn:
        queued = conn.execute(
            "SELECT payload->>'dataset_id' FROM jobs WHERE task_name = 'quality' ORDER BY id"
        ).fetchall()
    assert [q[0] for q in queued] == [v1["dataset_id"], v2["dataset_id"]]


def test_two_appends_to_the_same_dataset_cannot_fork_its_history(client):
    v1 = client.post("/datasets", files=csv(base_df(10))).json()
    first = client.post(f"/datasets/{v1['dataset_id']}/append", files=csv(base_df(5, start=10)))
    assert first.status_code == 201, first.text
    second = client.post(f"/datasets/{v1['dataset_id']}/append", files=csv(base_df(5, start=20)))
    assert second.status_code == 409 and "newest version" in second.json()["detail"]
    chain = client.get(f"/datasets/{first.json()['dataset_id']}/lineage").json()["versions"]
    assert [v["version"] for v in chain] == [2, 1]


def test_the_dataset_list_is_newest_first_and_marks_which_can_still_be_appended_to(
    client, stranger
):
    first = upload(client, pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))["dataset_id"]
    more = pd.DataFrame({"a": [3], "b": ["z"]})
    child = client.post(f"/datasets/{first}/append", files=csv(more)).json()["dataset_id"]
    rows = client.get("/datasets").json()["datasets"]
    assert [r["dataset_id"] for r in rows] == [child, first]
    by_id = {r["dataset_id"]: r for r in rows}
    assert (by_id[first]["is_newest"], by_id[child]["is_newest"]) == (False, True)
    assert (by_id[child]["version"], by_id[child]["parent_id"]) == (2, first)
    assert (by_id[child]["rows"], by_id[child]["columns"]) == (3, 2)
    assert stranger.get("/datasets").json() == {"datasets": []}
