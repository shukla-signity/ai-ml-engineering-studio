"""Anthropic's Messages API. Structured output is a forced tool call whose input schema is
the schema we want back, which the API validates for us before we validate it again."""

from typing import Any

import httpx

from studio.llm.adapters.http import make_client, send
from studio.llm.base import Credential, InvalidResponse, Message

API_VERSION = "2023-06-01"
TOOL = "respond"
MAX_TOKENS = 4096


class AnthropicClient:
    def __init__(
        self,
        *,
        base_url: str,
        credential: Credential,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.credential = credential
        self.transport = transport

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.credential.reveal(),
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        }

    def complete_json(
        self, messages: list[Message], schema: dict[str, Any], model: str, timeout: float
    ) -> dict[str, Any]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "messages": turns,
            "tools": [
                {
                    "name": TOOL,
                    "description": "Return the answer as structured data.",
                    "input_schema": schema,
                }
            ],
            "tool_choice": {"type": "tool", "name": TOOL},
        }
        if system:
            body["system"] = system
        with make_client(self.transport, timeout) as client:
            data = send(
                client,
                "POST",
                f"{self.base_url}/v1/messages",
                what="request",
                headers=self._headers(),
                json=body,
            )
        if data.get("stop_reason") == "max_tokens":
            raise InvalidResponse("the model's reply was cut off (output limit reached)")
        for block in data.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                args = block.get("input")
                if isinstance(args, dict):
                    return args
        raise InvalidResponse("the model did not return structured output")

    def list_models(self, timeout: float) -> list[str]:
        ids: list[str] = []
        after: str | None = None
        with make_client(self.transport, timeout) as client:
            for _ in range(10):  # the list is paged; a handful of pages is plenty
                params: dict[str, Any] = {"limit": 100}
                if after:
                    params["after_id"] = after
                data = send(
                    client,
                    "GET",
                    f"{self.base_url}/v1/models",
                    what="model list",
                    headers=self._headers(),
                    params=params,
                )
                items = data.get("data")
                ids += [
                    m["id"]
                    for m in items or []
                    if isinstance(m, dict) and isinstance(m.get("id"), str)
                ]
                if not data.get("has_more") or not data.get("last_id"):
                    break
                after = data["last_id"]
        return sorted(set(ids))
