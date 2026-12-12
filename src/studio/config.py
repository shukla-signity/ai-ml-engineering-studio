"""Application settings, read from environment variables (see .env.example)."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STUDIO_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://studio:studio@localhost:5434/studio"
    storage_dir: str = "storage_data"
    # Until Phase 4 adds authentication, every request belongs to this tenant.
    default_tenant: str = "default"

    # Worker timing (seconds). Keep stale_seconds comfortably above heartbeat_interval.
    worker_heartbeat_interval: float = 5
    worker_stale_seconds: float = 30
    worker_sweep_interval: float = 15
    worker_poll_interval: float = 1
    worker_cancel_grace: float = 10


def get_settings() -> Settings:
    return Settings()
