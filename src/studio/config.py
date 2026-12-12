"""Application settings, read from environment variables (see .env.example)."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STUDIO_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://studio:studio@localhost:5434/studio"
    storage_dir: str = "storage_data"


def get_settings() -> Settings:
    return Settings()
