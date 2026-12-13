import pytest

from studio.storage.keys import (
    MAX_KEY_BYTES,
    InvalidIdError,
    InvalidKeyError,
    attempt_prefix,
    check_id,
    new_id,
    parse_key,
    tenant_key,
    tenant_of,
    validate_key,
    validate_prefix,
)

# Every one of these must be refused as an object key.
EVIL_KEYS = [
    "",
    "x",
    "tenants",
    "tenants/t",  # a prefix, not an object
    "tenants/t/",
    "/etc/passwd",
    "/tenants/t/x",
    "tenants/t/../x",
    "tenants/t/./x",
    "tenants/../x/y",
    "tenants/t/..",
    "tenants/t//x",
    "tenants/t/a/",
    "tenants/T/x",  # tenant ids are lower-case
    "tenants/-t/x",
    "tenants/t-/x",
    "tenants/t_1/x",
    "tenants/t/a\\b",
    "tenants/t/..\\x",
    "tenants/t/%2e%2e/x",
    "tenants/t/a%2fb",
    "tenants/t/a\x00b",
    "tenants/t/a\nb",
    "tenants/t/a\n",  # '$'-anchored regexes would let a trailing newline through
    "tenants/t/.hidden",
    "tenants/t/.tmp-123",
    "tenants/t/é",
    "tenants/t/ａ",  # full-width letter
    "tenants/t/a b",
    "tenants/t/a:b",
    "other/t/x",
    "tenants/t/" + "a" * 129,
    "tenants/t/" + "/".join(["abcdefgh"] * 60),  # too long overall
    None,
    123,
]

EVIL_PREFIXES = [
    "",
    "tenants",
    "../x",
    "tenants/t/..",
    "tenants/t//x",
    "tenants/T",
    "tenants/t/",
    "tenants/t/a\nb",
    "/tenants/t",
]


@pytest.mark.parametrize("key", EVIL_KEYS)
def test_evil_keys_are_rejected(key):
    with pytest.raises(InvalidKeyError):
        validate_key(key)


@pytest.mark.parametrize("prefix", EVIL_PREFIXES)
def test_evil_prefixes_are_rejected(prefix):
    with pytest.raises(InvalidKeyError):
        validate_prefix(prefix)


@pytest.mark.parametrize(
    "key",
    [
        "tenants/acme/datasets/" + "a" * 32 + "/data.parquet",
        "tenants/a/x",
        "tenants/a1-b2/jobs/7/attempt-1/model.joblib",
        "tenants/t/a.b_c-d",
        "tenants/t/" + "a" * 128,
    ],
)
def test_legal_keys_are_accepted(key):
    assert validate_key(key) == key


def test_prefix_may_name_a_whole_tenant():
    assert validate_prefix("tenants/acme") == "tenants/acme"
    assert validate_prefix("tenants/acme/jobs/7/attempt-1")


def test_tenant_key_builds_and_validates_each_part():
    assert tenant_key("acme", "datasets", "abc", "data.parquet") == (
        "tenants/acme/datasets/abc/data.parquet"
    )
    for bad in ("..", "a/b", "", ".", "a b", "x\n"):
        with pytest.raises(InvalidKeyError):
            tenant_key("acme", "datasets", bad)
    for bad_tenant in ("", "Acme", "../x", "a/b", "a b"):
        with pytest.raises(InvalidKeyError):
            tenant_key(bad_tenant, "x")


def test_tenant_key_length_limit():
    with pytest.raises(InvalidKeyError):
        tenant_key("t", *["a" * 100] * 5)
    assert len(tenant_key("t", "a" * 100).encode()) < MAX_KEY_BYTES


def test_parse_key_and_tenant_of():
    assert parse_key("tenants/acme/jobs/7/f") == ("acme", ("jobs", "7", "f"))
    assert tenant_of("tenants/acme/jobs/7/f") == "acme"
    assert tenant_of("tenants/acme") == "acme"


def test_attempt_prefix_is_attempt_scoped_and_validated():
    assert attempt_prefix("acme", 7, 2) == "tenants/acme/jobs/7/attempt-2"
    assert attempt_prefix("acme", 7, 1) != attempt_prefix("acme", 7, 10)
    with pytest.raises(InvalidKeyError):
        attempt_prefix("../x", 1, 1)
    with pytest.raises(ValueError):
        attempt_prefix("acme", "1; drop", 1)  # job ids must be integers


def test_ids():
    good = new_id()
    assert check_id(good) == good
    for bad in ("", "../../x", good.upper(), good + "0", good[:-1], "g" * 32, good + "\n", None):
        with pytest.raises(InvalidIdError):
            check_id(bad)
