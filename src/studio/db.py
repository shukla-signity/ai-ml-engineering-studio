"""Database helpers: DSN conversion and running Alembic migrations."""

from pathlib import Path

from alembic import command
from alembic.config import Config

ROOT = Path(__file__).resolve().parents[2]


def sqlalchemy_url(dsn: str) -> str:
    """Alembic uses SQLAlchemy, which needs the psycopg 3 driver spelled out."""
    return dsn.replace("postgresql://", "postgresql+psycopg://", 1)


def upgrade(dsn: str, revision: str = "head") -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    # '%' must be doubled because Alembic's config uses ini-style interpolation.
    cfg.set_main_option("sqlalchemy.url", sqlalchemy_url(dsn).replace("%", "%%"))
    command.upgrade(cfg, revision)
