"""One adapter for every API that speaks OpenAI's chat-completions protocol:
xAI Grok, OpenRouter, Google Gemini (its OpenAI-compatible endpoint), Ollama and others."""

import json
from typing import Any

import httpx

from studio.llm.adapters.http import make_client, parse_json_object, send
from studio.llm.base import Credential, InvalidResponse, Message

JSON_ONLY = (
    "Reply with a single JSON object and nothing else. It must follow this JSON schema:\n{schema}"
)


class OpenAICompatClient:
    def __init__(
        self,
        *,
        base_url: str,
        credential: Credential | None,
        supports_json_schema: bool,
        models_path: str = "/models",
        extra_headers: dict[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.credential = credential
        self.supports_json_schema = supports_json_schema
        self.models_path = models_path
        self.extra_headers = extra_headers or {}
        self.transport = transport

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.credential is not None and self.credential.reveal():
            headers["Authorization"] = f"Bearer {self.credential.reveal()}"
        return headers

    def complete_json(
        self, messages: list[Message], schema: dict[str, Any], model: str, timeout: float
    ) -> dict[str, Any]:
        messages = list(messages)
        if self.supports_json_schema:
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": schema},
            }
        else:  # JSON mode only guarantees *a* JSON object, so the schema goes in the prompt
            response_format = {"type": "json_object"}
            messages.append(
                {"role": "system", "content": JSON_ONLY.format(schema=json.dumps(schema))}
            )
        body = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "response_format": response_format,
        }
        with make_client(self.transport, timeout) as client:
            data = send(
                client,
                "POST",
                f"{self.base_url}/chat/completions",
                what="request",
                headers=self._headers(),
                json=body,
            )
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise InvalidResponse("the provider's reply had no message content") from None
        if choice.get("finish_reason") == "length":
            raise InvalidResponse("the model's reply was cut off (output limit reached)")
        return parse_json_object(content)

    def list_models(self, timeout: float) -> list[str]:
        with make_client(self.transport, timeout) as client:
            data = send(
                client,
                "GET",
                f"{self.base_url}{self.models_path}",
                what="model list",
                list_ok=True,
                headers=self._headers(),
            )
        # Most providers wrap the list in {"data": [...]}; some (Together) return it bare.
        items = data if isinstance(data, list) else data.get("data", data.get("models", []))
        ids = []
        for item in items if isinstance(items, list) else []:
            raw = item.get("id") or item.get("name") if isinstance(item, dict) else None
            if isinstance(raw, str):
                ids.append(raw.removeprefix("models/"))  # Gemini lists "models/<id>"
        return sorted(set(ids))
