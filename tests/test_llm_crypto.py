"""Credential encryption and log redaction."""

import logging

import pytest

from studio.llm import redact
from studio.llm.crypto import SecretBox, SecretsError, generate_master_key, parse_old_keys
from tests.llm_fakes import KEY

T, C = "acme", "a" * 32


def test_round_trip_and_fresh_nonce_each_time():
    box = SecretBox(generate_master_key())
    a, b = box.encrypt(KEY, T, C), box.encrypt(KEY, T, C)
    assert a[1] != b[1] and a[0] != b[0]  # same plaintext, different nonce and ciphertext
    assert KEY.encode() not in a[0]
    assert box.decrypt(*a, T, C) == KEY


def test_a_row_copied_to_another_tenant_or_credential_does_not_decrypt():
    box = SecretBox(generate_master_key())
    sealed = box.encrypt(KEY, T, C)
    with pytest.raises(SecretsError):
        box.decrypt(*sealed, "globex", C)
    with pytest.raises(SecretsError):
        box.decrypt(*sealed, T, "b" * 32)


def test_tampering_and_the_wrong_master_key_fail_closed():
    box = SecretBox(generate_master_key())
    ct, nonce, version = box.encrypt(KEY, T, C)
    flipped = bytes([ct[0] ^ 1]) + ct[1:]
    with pytest.raises(SecretsError):
        box.decrypt(flipped, nonce, version, T, C)
    with pytest.raises(SecretsError):
        SecretBox(generate_master_key()).decrypt(ct, nonce, version, T, C)
    with pytest.raises(SecretsError, match="key version 9"):
        box.decrypt(ct, nonce, 9, T, C)


@pytest.mark.parametrize("bad", ["", "short", "!!!not base64!!!", "QUJD"])
def test_a_malformed_master_key_is_refused_with_a_hint(bad):
    with pytest.raises(SecretsError, match="new-secrets-key"):
        SecretBox(bad)


def test_old_keys_still_decrypt_after_rotation():
    old, new = generate_master_key(), generate_master_key()
    sealed = SecretBox(old, 1).encrypt(KEY, T, C)
    rotated = SecretBox(new, 2, parse_old_keys(f"1:{old}"))
    assert rotated.decrypt(*sealed, T, C) == KEY
    assert rotated.encrypt(KEY, T, C)[2] == 2
    with pytest.raises(SecretsError):
        parse_old_keys("nonsense")


# ---- redaction ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        f"Authorization: Bearer {KEY}",
        f"headers={{'x-api-key': '{KEY}'}}",
        f"calling with api_key={KEY}",
        "key sk-ant-api03-abcdefghijklmnopqrstuv failed",
        "key AIzaSyA1234567890abcdefghijklmnop failed",
        "key xai-abcdefghijklmnop1234 failed",
        "key gsk_abcdefghijklmnopqrstuvwx failed",
        "token studio_" + "0" * 32 + "_" + "A" * 43,
    ],
)
def test_redact_removes_key_shaped_text(text):
    out = redact.redact(text)
    assert "redacted" in out
    secrets = (KEY, "abcdefghijklmnopqrstuv", "A" * 43, "abcdefghijklmnop1234")
    for secret in (*secrets, "abcdefghijklmnopqrstuvwx"):
        assert secret not in out


def test_redact_leaves_ordinary_text_alone():
    msg = "dataset 12 rows, model claude-x, status 200"
    assert redact.redact(msg) == msg


def test_installed_redaction_scrubs_every_logger_and_exception_text(caplog):
    redact.install()
    redact.install()  # idempotent
    with caplog.at_level(logging.INFO):
        logging.getLogger("some.library").info("sending Authorization: Bearer %s", KEY)
        try:
            raise RuntimeError(f"upstream said x-api-key={KEY}")
        except RuntimeError:
            logging.getLogger("studio.test").exception("boom")
    text = caplog.text + " ".join(r.getMessage() for r in caplog.records)
    assert KEY not in text and "redacted" in text
    assert logging.getLogger("httpx").level == logging.WARNING
