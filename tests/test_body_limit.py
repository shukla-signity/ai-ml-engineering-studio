"""Oversized request bodies are refused before the application reads them."""

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from studio.api.limits import MULTIPART_MARGIN, BodyLimitMiddleware


def make_app(file_limit=1000, json_limit=100):
    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware, file_limit=file_limit, json_limit=json_limit)
    reads = []

    @app.post("/echo")
    async def echo(request: Request):
        reads.append(1)
        return {"n": len(await request.body())}

    return app, reads


def test_a_declared_oversized_json_body_is_refused_without_being_read():
    app, reads = make_app()
    r = TestClient(app).post("/echo", content=b"x" * 101, headers={"content-type": "text/plain"})
    assert r.status_code == 413 and "larger than" in r.json()["detail"] and not reads


def test_a_body_within_the_limit_passes():
    app, _ = make_app()
    r = TestClient(app).post("/echo", content=b"x" * 100, headers={"content-type": "text/plain"})
    assert r.status_code == 200 and r.json() == {"n": 100}


def test_a_streamed_body_without_a_length_is_cut_off_at_the_limit():
    app, _ = make_app()

    def chunks():
        for _ in range(30):
            yield b"x" * 10

    r = TestClient(app).post("/echo", content=chunks(), headers={"content-type": "text/plain"})
    assert r.status_code == 413


def test_files_get_their_own_larger_limit():
    app, _ = make_app(file_limit=1000, json_limit=100)
    big = b"x" * (1000 + MULTIPART_MARGIN + 1)
    r = TestClient(app).post("/echo", content=big, headers={"content-type": "multipart/form-data"})
    assert r.status_code == 413
    ok = b"x" * 500
    r = TestClient(app).post("/echo", content=ok, headers={"content-type": "multipart/form-data"})
    assert r.status_code == 200
