"""``python -m studio.admin setup-secrets``: makes the encryption key once, never replaces one."""

import os
import stat

import pytest

from studio import admin
from studio.llm.crypto import SecretBox

KEY_NAME = "STUDIO_SECRETS_KEY"


@pytest.fixture(autouse=True)
def no_key_in_environment(monkeypatch):
    monkeypatch.delenv(KEY_NAME, raising=False)


def key_in(path) -> str:
    for line in path.read_text().splitlines():
        if line.startswith(f"{KEY_NAME}="):
            return line.split("=", 1)[1]
    return ""


def test_creates_the_file_with_a_working_key_only_you_can_read(tmp_path):
    env = tmp_path / ".env"
    assert admin.setup_secrets(env) == "created"
    key = key_in(env)
    assert len(key) >= 40
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    box = SecretBox(key, 1)  # the generated key really encrypts and decrypts
    ciphertext, nonce, version = box.encrypt("sk-test-123", "acme", "c" * 32)
    assert box.decrypt(ciphertext, nonce, version, "acme", "c" * 32) == "sk-test-123"


def test_fills_an_empty_line_and_leaves_every_other_line_alone(tmp_path):
    env = tmp_path / ".env"
    env.write_text("A=1\n# note\nSTUDIO_SECRETS_KEY=\nB=two words\n")
    assert admin.setup_secrets(env) == "filled"
    lines = env.read_text().splitlines()
    assert lines[0] == "A=1" and lines[1] == "# note" and lines[3] == "B=two words"
    assert lines[2].startswith("STUDIO_SECRETS_KEY=") and len(lines[2]) > 40


def test_adds_a_line_when_the_file_has_no_trailing_newline(tmp_path):
    env = tmp_path / ".env"
    env.write_text("A=1")
    assert admin.setup_secrets(env) == "created"
    lines = env.read_text().splitlines()
    assert lines[0] == "A=1" and lines[1].startswith("STUDIO_SECRETS_KEY=")


def test_a_commented_out_example_is_not_mistaken_for_a_key(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# STUDIO_SECRETS_KEY=abc\n")
    assert admin.setup_secrets(env) == "created"
    assert env.read_text().startswith("# STUDIO_SECRETS_KEY=abc\n")


def test_an_existing_key_is_never_replaced(tmp_path):
    env = tmp_path / ".env"
    env.write_text("STUDIO_SECRETS_KEY=keep-me\n")
    before = env.read_bytes()
    assert admin.setup_secrets(env) == "exists"
    assert env.read_bytes() == before


def test_a_key_set_in_the_environment_is_respected(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_NAME, "from-the-environment")
    env = tmp_path / ".env"
    assert admin.setup_secrets(env) == "set_in_environment"
    assert not env.exists()


def test_the_command_never_prints_the_key(tmp_path, capsys):
    env = tmp_path / ".env"
    assert admin.main(["setup-secrets", "--env-file", str(env)]) == 0
    out = capsys.readouterr()
    assert key_in(env) not in out.out + out.err
    assert "Restart the API" in out.out
    assert admin.main(["setup-secrets", "--env-file", str(env)]) == 0  # running it again is safe
    assert "left unchanged" in capsys.readouterr().out


def test_no_temporary_file_is_left_behind(tmp_path):
    admin.setup_secrets(tmp_path / ".env")
    assert os.listdir(tmp_path) == [".env"]
