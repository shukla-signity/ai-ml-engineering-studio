"""Cap request body size before the framework reads the body.

FastAPI parses a body before it resolves dependencies, so without this an anonymous client
could make the server buffer or spool gigabytes before the 401 (or the upload's own 50 MB
check) is ever reached. The limit is checked on ``Content-Length`` and, for bodies sent
without one, on the bytes actually received.
"""

import json

JSON_LIMIT = 8 * 1024 * 1024
MULTIPART_MARGIN = 1024 * 1024  # multipart framing around a file at its own limit


class _TooLarge(Exception):
    pass


class BodyLimitMiddleware:
    def __init__(self, app, *, file_limit: int, json_limit: int = JSON_LIMIT):
        self.app = app
        self.file_limit = file_limit + MULTIPART_MARGIN
        self.json_limit = json_limit

    def _limit(self, scope) -> int:
        ctype = dict(scope["headers"]).get(b"content-type", b"")
        return self.file_limit if ctype.startswith(b"multipart/") else self.json_limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self._limit(scope)
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            return await self._reject(send, limit)

        seen = 0
        started = False

        async def counting_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise _TooLarge
            return message

        async def tracking_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _TooLarge:
            if not started:
                await self._reject(send, limit)

    @staticmethod
    async def _reject(send, limit: int) -> None:
        body = json.dumps({"detail": f"request body larger than {limit // (1024 * 1024)} MB"})
        await send({"type": "http.response.start", "status": 413, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())
        ]})  # fmt: skip
        await send({"type": "http.response.body", "body": body.encode()})
