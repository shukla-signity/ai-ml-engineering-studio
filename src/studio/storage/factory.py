from studio.config import Settings
from studio.storage.local import LocalBackend
from studio.storage.objects import ObjectStore
from studio.storage.registry import ObjectRegistry


def build_store(settings: Settings) -> ObjectStore:
    """Choose the backend here. Today: local disk. Garage/S3 would be a new class."""
    return ObjectStore(LocalBackend(settings.storage_dir), ObjectRegistry(settings.database_url))
