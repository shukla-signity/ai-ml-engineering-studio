"""A fake network for AI providers: scripted responses per host, and a record of every
request (so tests can assert what was sent, and that a key never went where it shouldn't)."""

import json
from collections.abc import Callable

import httpx

KEY = "sk-test-0123456789abcdefghijklmnop"  # a stand-in provider key; tests grep for it


def openai_reply(obj: dict, finish: str = "stop") -> httpx.Response:
    body = {"choices": [{"message": {"content": json.dumps(obj)}, "finish_reason": finish}]}
    return httpx.Response(200, json=body)


def anthropic_reply(obj: dict) -> httpx.Response:
    block = {"type": "tool_use", "name": "respond", "input": obj}
    return httpx.Response(200, json={"content": [block], "stop_reason": "tool_use"})


def models_reply(*ids: str, key: str = "id") -> httpx.Response:
    return httpx.Response(200, json={"data": [{key: i} for i in ids]})


def error(status: int, code: str = "x", headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, json={"error": {"type": code, "message": "SECRET-DETAIL"}},
                          headers=headers)  # fmt: skip


class Router:
    """``router.script(host, *responses)`` queues responses (the last one repeats);
    ``router.handle(host, fn)`` answers every request with ``fn(request)``."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self._scripts: dict[str, list] = {}
        self._fns: dict[str, Callable[[httpx.Request], httpx.Response]] = {}

    def script(self, host: str, *responses) -> "Router":
        self._scripts[host] = list(responses)
        return self

    def handle(self, host: str, fn) -> "Router":
        self._fns[host] = fn
        return self

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host = request.url.host
        if host in self._fns:
            return self._fns[host](request)
        queue = self._scripts.get(host)
        if not queue:
            return error(500, "no_script")
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item(request) if callable(item) else item

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def to(self, host: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.host == host]

    def everything_sent(self) -> str:
        return " ".join(
            f"{r.method} {r.url} {dict(r.headers)} {r.content.decode(errors='replace')}"
            for r in self.requests
        )
