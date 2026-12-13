"""Encryption of stored provider credentials: AES-256-GCM, a fresh random nonce each time.

The associated data binds a ciphertext to ``tenant_id|credential_id``: a row copied into
another tenant (or onto another credential) fails to decrypt, rather than yielding a key.

The master key comes from the environment, never the database. ``key_version`` is stored
with every ciphertext, so a new master key can be introduced while old rows stay readable
until ``python -m studio.admin reencrypt-secrets`` upgrades them.
"""

import base64
import binascii
import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY_BYTES = 32
NONCE_BYTES = 12


class SecretsError(Exception):
    """Encryption is not set up, or a stored secret cannot be decrypted."""


def generate_master_key() -> str:
    return base64.urlsafe_b64encode(os.urandom(KEY_BYTES)).decode()


def _decode_key(text: str) -> bytes:
    try:
        key = base64.urlsafe_b64decode(text.strip() + "=" * (-len(text.strip()) % 4))
    except (binascii.Error, ValueError):
        key = b""
    if len(key) != KEY_BYTES:
        raise SecretsError(
            "the secrets key must be 32 random bytes, base64-encoded; "
            "create one with `python -m studio.admin new-secrets-key`"
        )
    return key


def parse_old_keys(spec: str) -> dict[int, str]:
    """``"1:<key>,2:<key>"`` -> {1: key, 2: key}."""
    out: dict[int, str] = {}
    for part in filter(None, (p.strip() for p in (spec or "").split(","))):
        version, _, key = part.partition(":")
        if not version.isdigit() or not key:
            raise SecretsError("STUDIO_SECRETS_OLD_KEYS must look like '1:<key>,2:<key>'")
        out[int(version)] = key
    return out


class SecretBox:
    def __init__(
        self, current_key: str, current_version: int = 1, old_keys: dict[int, str] | None = None
    ):
        self.current_version = current_version
        self._keys = {v: _decode_key(k) for v, k in (old_keys or {}).items()}
        self._keys[current_version] = _decode_key(current_key)

    @staticmethod
    def aad(tenant_id: str, credential_id: str) -> bytes:
        return f"{tenant_id}|{credential_id}".encode()

    def encrypt(
        self, plaintext: str, tenant_id: str, credential_id: str
    ) -> tuple[bytes, bytes, int]:
        """Returns (ciphertext, nonce, key_version)."""
        nonce = os.urandom(NONCE_BYTES)
        sealed = AESGCM(self._keys[self.current_version]).encrypt(
            nonce, plaintext.encode(), self.aad(tenant_id, credential_id)
        )
        return sealed, nonce, self.current_version

    def decrypt(
        self, ciphertext: bytes, nonce: bytes, key_version: int, tenant_id: str, credential_id: str
    ) -> str:
        key = self._keys.get(key_version)
        if key is None:
            raise SecretsError(f"no master key is configured for key version {key_version}")
        try:
            return (
                AESGCM(key)
                .decrypt(bytes(nonce), bytes(ciphertext), self.aad(tenant_id, credential_id))
                .decode()
            )
        except InvalidTag:
            # wrong master key, a tampered row, or a row moved to another tenant/credential
            raise SecretsError("a stored credential could not be decrypted") from None
