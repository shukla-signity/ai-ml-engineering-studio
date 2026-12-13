import io
import json

import numpy as np
import polars as pl
import psycopg
import pytest

from studio.datasets import (
    MAX_COLUMNS,
    DatasetError,
    DatasetRepo,
    ingest_csv,
    parse_csv,
    read_dataset,
    safe_name,
)
from studio.storage.keys import InvalidIdError, new_id, tenant_key
from tests.test_train import train_model


def make_csv(header: str, *rows: str) -> bytes:
    return ("\n".join([header, *rows]) + "\n").encode()


def col(profile, name):
    return next(c for c in profile["columns"] if c["name"] == name)


def codes(profile):
    return {(w["column"], w["code"]) for w in profile["warnings"]}


# ---- ingestion ----------------------------------------------------------------


def test_types_are_detected_and_dates_stay_text():
    data = make_csv("id,price,name,ok,when", "1,1.5,a,true,2024-01-01", "2,2.5,b,false,2024-01-02")
    p = ingest_csv(data).profile
    kinds = {c["name"]: c["dtype"] for c in p["columns"]}
    assert kinds == {
        "id": "integer",
        "price": "float",
        "name": "string",
        "ok": "boolean",
        "when": "string",
    }
    assert p["rows"] == 2


def test_numeric_stats():
    c = col(ingest_csv(make_csv("x", "1", "2", "3", "6")).profile, "x")
    assert (c["min"], c["max"], c["mean"], c["n_unique"], c["nulls"]) == (1, 6, 3.0, 4, 0)


@pytest.mark.parametrize("missing", ["", "NA", "N/A", "NaN", "nan", "null", "NULL", "None"])
def test_common_missing_markers_become_null(missing):
    c = col(ingest_csv(make_csv("a,b", f"1,{missing}", "2,x", "3,y")).profile, "b")
    assert c["nulls"] == 1 and c["null_pct"] == 33.33


def test_utf8_bom_is_handled_and_names_are_stripped():
    data = b"\xef\xbb\xbf age , city \n1,x\n2,y\n"
    assert [c["name"] for c in ingest_csv(data).profile["columns"]] == ["age", "city"]


def test_quoted_commas_and_newlines_in_fields():
    data = b'"a,b",c\n"x, y","line1\nline2"\n'
    ing = ingest_csv(data)
    assert ing.frame.columns == ["a,b", "c"] and ing.frame.height == 1


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "empty"),
        (b"a,b\n", "no data rows"),
        (b"a,a\n1,2\n", "duplicate column name: 'a'"),
        (b"a, a\n1,2\n", "duplicate column name: 'a'"),
        (b"a,\n1,2\n", "column 2 has an empty name"),
        (b"a,b\n1,2\n3\n4,5,6\n", "could not parse CSV"),
        ("a,b\n1,caf\xe9\n".encode("latin1"), "UTF-8"),
        (b"\xff\xfe\x00\x00", "UTF-8"),
        ((",".join(f"c{i}" for i in range(MAX_COLUMNS + 1)) + "\n1\n").encode(), "too many"),
        (("x" * 129 + ",b\n1,2\n").encode(), "unusable name"),
        (b"a\x07b,c\n1,2\n", "unusable name"),
    ],
)
def test_unusable_files_are_rejected_with_a_clear_message(data, message):
    with pytest.raises(DatasetError, match=message):
        ingest_csv(data)


def test_a_late_stray_string_makes_the_column_text_instead_of_crashing():
    data = make_csv("a", *["1"] * 12000, "oops")
    assert col(ingest_csv(data).profile, "a")["dtype"] == "string"  # whole file scanned


def test_infinite_values_are_replaced_and_reported():
    data = make_csv("a,b", "1,inf", "2,-inf", "3,1.5", "4,2.5")
    ing = ingest_csv(data)
    b = col(ing.profile, "b")
    assert b["nulls"] == 2 and b["min"] == 1.5 and b["max"] == 2.5
    assert ("b", "non_finite_replaced") in codes(ing.profile)
    json.dumps(ing.profile, allow_nan=False)  # must be valid JSON for Postgres


def test_profile_is_always_valid_json():
    data = make_csv("a,b,c", "1,x,", "2,y,", "3,,")
    json.dumps(ingest_csv(data).profile, allow_nan=False)


def test_data_quality_warnings():
    rows = [f"{i},u{i},same,NA,{'x' if i % 4 else ''}" for i in range(40)]
    p = ingest_csv(make_csv("n,ident,const,empty,sparse", *rows)).profile
    w = codes(p)
    assert ("ident", "looks_like_id") in w
    assert ("const", "constant") in w
    assert ("empty", "all_null") in w
    assert ("sparse", "mostly_missing") not in w  # only 25% missing
    p2 = ingest_csv(make_csv("a,b", *[f"{i}," + ("" if i % 4 else "x") for i in range(40)])).profile
    assert ("b", "mostly_missing") in codes(p2)
    assert ("n", "looks_like_id") not in w  # numbers are not flagged as ids


def test_all_empty_column_is_kept_as_text_and_warned():
    p = ingest_csv(make_csv("a,b", "1,NA", "2,NA")).profile
    assert col(p, "b")["nulls"] == 2 and ("b", "all_null") in codes(p)


def test_parquet_roundtrip_is_lossless():
    ing = ingest_csv(make_csv("a,b,c", "1,x,1.5", "2,,2.5", "3,z,"))
    assert pl.read_parquet(io.BytesIO(ing.parquet)).equals(ing.frame)


def test_ingested_data_trains_a_model_end_to_end():
    rng = np.random.default_rng(0)
    rows = [
        f"{a},{c},{'true' if a > 40 else 'false'},{a * 10 + (200 if c == 'x' else 0)}"
        for a, c in zip(rng.integers(18, 70, 120), rng.choice(["x", "y", "z"], 120), strict=True)
    ]
    ing = ingest_csv(make_csv("age,city,flag,spend", *rows))
    df = pl.read_parquet(io.BytesIO(ing.parquet)).to_pandas()
    _, info = train_model(df, "spend", "regression")
    assert info["metrics"]["r2"] > 0.9
    assert "flag" in info["categorical_features"] or "flag" in info["numeric_features"]


def test_parse_csv_returns_clean_frame_and_warnings():
    df, warnings = parse_csv(make_csv("a", "1", "inf"))
    assert df.columns == ["a"] and warnings[0]["code"] == "non_finite_replaced"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("report.csv", "report.csv"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\data.csv", "data.csv"),
        ("my data?.csv", "my data_.csv"),
        ("", "dataset.csv"),
        (None, "dataset.csv"),
        ("a" * 300 + ".csv", "a" * 100),
        ("..", "dataset.csv"),
        (".hidden", "hidden"),
    ],
)
def test_safe_name(raw, expected):
    assert safe_name(raw) == expected


# ---- repository (needs Postgres) ----------------------------------------------


def stored_dataset(store, repo, tenant="acme", **kw):
    ing = ingest_csv(make_csv("a,b", "1,x", "2,y"))
    dataset_id = new_id()
    key = tenant_key(tenant, "datasets", dataset_id, "data.parquet")
    store.put(key, ing.parquet)
    repo.create(
        tenant_id=tenant,
        dataset_id=dataset_id,
        name="t.csv",
        row_count=ing.profile["rows"],
        profile=ing.profile,
        object_key=key,
        **kw,
    )
    return dataset_id, key, ing


def test_repo_roundtrip_and_tenant_scoping(store, clean_db):
    repo = DatasetRepo(clean_db)
    dataset_id, key, ing = stored_dataset(store, repo)
    row = repo.get("acme", dataset_id)
    assert row["object_key"] == key and row["profile"] == ing.profile
    assert row["sha256"] == store.registry.get(key).sha256
    assert repo.get("globex", dataset_id) is None  # another tenant sees nothing
    assert repo.get("acme", new_id()) is None
    with pytest.raises(InvalidIdError):
        repo.get("acme", "../../x")


def test_dataset_cannot_reference_an_unrecorded_object(store, clean_db):
    repo = DatasetRepo(clean_db)
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        repo.create(
            tenant_id="acme",
            dataset_id=new_id(),
            name="x",
            row_count=1,
            profile={"rows": 1, "columns": [], "warnings": []},
            object_key="tenants/acme/datasets/nope/data.parquet",
        )


def test_deleting_a_datasets_file_record_is_blocked_while_the_dataset_exists(store, clean_db):
    repo = DatasetRepo(clean_db)
    _, key, _ = stored_dataset(store, repo)
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        store.registry.delete(key)


def test_read_dataset_verifies_the_hash(store, backend, clean_db):
    from studio.storage.base import IntegrityError

    repo = DatasetRepo(clean_db)
    _, key, ing = stored_dataset(store, repo)
    assert read_dataset(store, key).shape == (2, 2)
    (backend.root / key).write_bytes(ing.parquet[:-5] + b"XXXXX")
    with pytest.raises(IntegrityError):
        read_dataset(store, key)
