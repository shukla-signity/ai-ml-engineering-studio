"""HTTP plumbing shared by the adapters: one request path, one error mapping."""

import json
import re
from typing import Any

import httpx

from studio.llm.base import (
    AuthError,
    BadRequest,
    InvalidResponse,
    LLMError,
    ModelNotFound,
    ProviderUnavailable,
    RateLimited,
    Timeout,
    safe_code,
)

MAX_RETRY_AFTER = 30.0
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def error_code(response: httpx.Response) -> str | None:
    """The provider's own error code/type, if the body has a short plain one. The body is
    never echoed: only this code is."""
    try:
        body = response.json()
    except ValueError:
        return None
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, list) and err:  # some gateways wrap errors in a list
        err = err[0]
    if isinstance(err, dict):
        return (
            safe_code(err.get("type")) or safe_code(err.get("code")) or safe_code(err.get("status"))
        )
    return safe_code(err)


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    try:
        return min(max(float(raw), 0.0), MAX_RETRY_AFTER) if raw is not None else None
    except ValueError:
        return None  # an HTTP-date; not worth parsing, the default backoff applies


def raise_for_status(response: httpx.Response, *, what: str) -> None:
    """Turn a non-2xx response into the matching LLMError. ``what`` is "model list" or
    "request": a place in the sentence, never user data."""
    status = response.status_code
    if status < 400:
        return
    code = error_code(response)
    detail = f"{what} failed with HTTP {status}" + (f" ({code})" if code else "")
    # Gemini answers an invalid key with 400 and API_KEY_INVALID
    if status in (401, 403) or (status == 400 and code and "api_key" in code.lower()):
        raise AuthError(f"the provider rejected the API key ({detail})")
    if status == 402:
        raise AuthError(f"the provider reports no credit or quota ({detail})")
    if status == 404:
        raise ModelNotFound(f"model or endpoint not found ({detail})")
    if status == 408:
        raise Timeout(f"the provider timed out ({detail})")
    if status == 429:
        raise RateLimited(f"rate limited ({detail})", retry_after=_retry_after(response))
    if status >= 500 or status == 529:
        raise ProviderUnavailable(f"the provider is unavailable ({detail})")
    raise BadRequest(f"the provider refused the request ({detail})")


def send(
    client: httpx.Client, method: str, url: str, *, what: str, list_ok: bool = False, **kw: Any
) -> Any:
    try:
        response = client.request(method, url, **kw)
    except httpx.TimeoutException as exc:
        raise Timeout("the provider did not answer in time") from exc
    except httpx.HTTPError as exc:  # connection refused, DNS, TLS ...
        raise ProviderUnavailable(f"cannot reach the provider ({type(exc).__name__})") from None
    raise_for_status(response, what=what)
    try:
        body = response.json()
    except ValueError:
        raise InvalidResponse(f"the provider's {what} reply was not JSON") from None
    if not isinstance(body, dict) and not (list_ok and isinstance(body, list)):
        raise InvalidResponse(f"the provider's {what} reply had an unexpected shape")
    return body


def parse_json_object(text: str) -> dict[str, Any]:
    """The JSON object in a model's text reply. Accepts a ```json fence, as models add them
    even when asked not to; anything else that isn't an object is InvalidResponse."""
    if not isinstance(text, str) or not text.strip():
        raise InvalidResponse("the model returned no content")
    match = _FENCE.match(text)
    candidate = match.group(1) if match else text
    try:
        value = json.loads(candidate)
    except ValueError:
        raise InvalidResponse("the model's reply was not valid JSON") from None
    if not isinstance(value, dict):
        raise InvalidResponse("the model's reply was JSON but not an object")
    return value


def make_client(transport: httpx.BaseTransport | None, timeout: float) -> httpx.Client:
    # no redirects: a redirect would resend the key to wherever it points
    return httpx.Client(transport=transport, timeout=timeout, follow_redirects=False)


__all__ = [
    "LLMError",
    "error_code",
    "make_client",
    "parse_json_object",
    "raise_for_status",
    "send",
]
