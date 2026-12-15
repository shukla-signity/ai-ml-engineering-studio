"""The one entry point the rest of the application uses to ask an LLM something.

``LLMService.run`` resolves the tenant's provider, calls it with a timeout and bounded
retries, validates the reply against a Pydantic model (whatever the provider promises about
schemas), re-asks once if the reply is malformed, and uses an explicitly configured fallback
only when the provider is down, slow or rate-limiting. It never falls back on a rejected key
or a malformed answer: those are the same on any provider or need a person.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from studio.llm.base import AuthError, InvalidResponse, LLMError, Message
from studio.llm.config import LLMConfigManager, LLMCredentialInvalid, Target

log = logging.getLogger("studio.llm")

M = TypeVar("M", bound=BaseModel)
MAX_BACKOFF = 10.0


@dataclass
class LLMResult:
    value: BaseModel
    raw: dict[str, Any]
    provider: str
    model: str
    source: str  # "tenant" | "platform"
    fallback_used: bool
    repaired: bool  # needed the one re-ask


class LLMService:
    def __init__(
        self,
        manager: LLMConfigManager,
        *,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float | None = None,
        max_attempts: int | None = None,
    ):
        self.manager = manager
        self.sleep = sleep
        self.timeout = timeout or manager.settings.llm_timeout_seconds
        self.max_attempts = max_attempts or manager.settings.llm_max_attempts

    def run(
        self,
        tenant_id: str,
        feature: str,
        messages: list[Message],
        response_model: type[M],
        *,
        schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        chain = self.manager.resolve(tenant_id, feature)  # may raise LLMNotConfigured
        schema = schema or response_model.model_json_schema()
        last: LLMError | None = None
        for index, target in enumerate(chain):
            try:
                value, raw, repaired = self._ask(
                    tenant_id, target, messages, schema, response_model
                )
            except LLMError as exc:
                if isinstance(exc, AuthError):
                    # a key that stopped working: stop using it, loudly, until an admin fixes it
                    if target.credential_id:
                        self.manager.mark_invalid(tenant_id, target.credential_id, exc.code)
                    if index == 0 or last is None:
                        raise LLMCredentialInvalid(
                            "the configured AI provider key was rejected"
                        ) from exc
                    raise last from None  # the fallback's key is bad; report why we needed it
                if not exc.fallback_ok:
                    raise
                last = exc
                log.warning("provider %s/%s failed (%s)", target.provider, target.model, exc.code)
                continue
            self.manager.record_usage(tenant_id, target.source)
            if index > 0:
                self.manager.audit(
                    tenant_id,
                    "system",
                    "fallback_used",
                    target.provider,
                    target.model,
                    {"after": chain[0].provider, "reason": last.code if last else None},
                )
            return LLMResult(
                value, raw, target.provider, target.model, target.source, index > 0, repaired
            )
        assert last is not None
        raise last

    def _ask(
        self,
        tenant_id: str,
        target: Target,
        messages: list[Message],
        schema: dict[str, Any],
        response_model: type[M],
    ) -> tuple[M, dict[str, Any], bool]:
        client = self.manager.client_for(tenant_id, target)
        convo = list(messages)
        for repair in (False, True):
            raw = self._call(client, convo, schema, target.model)
            try:
                return response_model.model_validate(raw), raw, repair
            except ValidationError as exc:
                if repair:
                    raise InvalidResponse(
                        "the model's reply did not match the required format, even after "
                        "being asked again"
                    ) from None
                convo = [
                    *messages,
                    {"role": "assistant", "content": _brief(raw)},
                    {
                        "role": "user",
                        "content": "That reply did not match the required JSON schema: "
                        + _problems(exc)
                        + " Reply again with only a corrected JSON object.",
                    },
                ]
        raise AssertionError("unreachable")

    def _call(self, client, messages, schema, model) -> dict[str, Any]:
        for attempt in range(1, self.max_attempts + 1):
            try:
                return client.complete_json(messages, schema, model, self.timeout)
            except LLMError as exc:
                if not exc.retryable or attempt == self.max_attempts:
                    raise
                delay = exc.retry_after if exc.retry_after is not None else 2 ** (attempt - 1)
                self.sleep(min(delay, MAX_BACKOFF))
        raise AssertionError("unreachable")


def _brief(raw: dict[str, Any], limit: int = 2000) -> str:
    text = json.dumps(raw)
    return text if len(text) <= limit else text[:limit] + " ..."


def _problems(exc: ValidationError, limit: int = 5) -> str:
    items = [
        f"{'.'.join(str(p) for p in e['loc']) or 'reply'}: {e['msg']}" for e in exc.errors()[:limit]
    ]
    return "; ".join(items) + "."
