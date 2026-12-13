"""The contract every provider adapter meets, and the errors it may raise.

Error messages are built from a status code and a provider error *code*, never from a
request header or a response body, so a key can't leak through an exception.
"""

import re
from typing import Any, Protocol

from pydantic import SecretStr

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}

_SAFE_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,60}")


class LLMError(Exception):
    """Base class. ``code`` is a stable machine-readable string; ``str(exc)`` is safe to show."""

    code = "llm_error"
    #: may a configured fallback provider be tried after this error?
    fallback_ok = False
    #: is it worth retrying the same provider?
    retryable = False

    def __init__(self, message: str | None = None, *, retry_after: float | None = None):
        super().__init__(message or self.code)
        self.retry_after = retry_after


class AuthError(LLMError):
    code = "provider_auth"


class ModelNotFound(LLMError):
    code = "model_not_found"


class RateLimited(LLMError):
    code = "rate_limited"
    fallback_ok = True
    retryable = True


class Timeout(LLMError):
    code = "timeout"
    fallback_ok = True
    retryable = True


class ProviderUnavailable(LLMError):
    code = "provider_unavailable"
    fallback_ok = True
    retryable = True


class InvalidResponse(LLMError):
    """The provider answered, but not with usable JSON of the requested shape."""

    code = "invalid_response"


class BadRequest(LLMError):
    """The provider refused the request itself (a 4xx that is not auth, model or rate)."""

    code = "bad_request"


def safe_code(value: Any) -> str | None:
    """A provider's error code/type if it is short and plain, else None."""
    return value if isinstance(value, str) and _SAFE_CODE.fullmatch(value) else None


class LLMClient(Protocol):
    """What an adapter offers. Adapters hold the credential; callers never see it."""

    def complete_json(
        self, messages: list[Message], schema: dict[str, Any], model: str, timeout: float
    ) -> dict[str, Any]:
        """One request; the reply parsed as a JSON object. Raises an LLMError."""

    def list_models(self, timeout: float) -> list[str]:
        """Model ids the credential can use. Raises an LLMError."""


class Credential:
    """An API key that cannot be printed by accident."""

    __slots__ = ("_secret",)

    def __init__(self, secret: str):
        self._secret = SecretStr(secret)

    def reveal(self) -> str:
        return self._secret.get_secret_value()

    def __repr__(self) -> str:
        return "Credential(***)"

    __str__ = __repr__
