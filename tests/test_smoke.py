import studio
from studio.config import get_settings


def test_version():
    assert studio.__version__ == "0.1.0"


def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("STUDIO_DATABASE_URL", raising=False)
    assert get_settings().database_url.startswith("postgresql://")


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("STUDIO_STORAGE_DIR", "/tmp/x")
    assert get_settings().storage_dir == "/tmp/x"
