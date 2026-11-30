import httpx
import pytest
from fastapi import FastAPI, Request

from grounded_rag.api.app import create_app
from grounded_rag.api.errors import register_error_handlers
from grounded_rag.api.middleware import BodySizeLimitMiddleware, RequestContextMiddleware
from grounded_rag.config import Settings


def build_app(limit: int = 1024) -> FastAPI:
    app = FastAPI()
    register_error_handlers(app)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=limit)
    app.add_middleware(RequestContextMiddleware)

    @app.post("/upload")
    async def upload(request: Request) -> dict[str, int]:
        return {"bytes": len(await request.body())}

    return app


@pytest.fixture
def client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=build_app(), raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def test_a_body_within_the_limit_is_accepted(client: httpx.AsyncClient) -> None:
    response = await client.post("/upload", content=b"x" * 1024)

    assert response.status_code == 200
    assert response.json() == {"bytes": 1024}


async def test_a_declared_oversized_body_is_rejected_before_being_read(
    client: httpx.AsyncClient,
) -> None:
    response = await client.post("/upload", content=b"x" * 2000)

    assert response.status_code == 413
    error = response.json()["error"]
    assert error["code"] == "payload_too_large"
    assert response.headers["x-request-id"] == error["request_id"]


async def test_a_streamed_body_without_a_length_is_cut_off_at_the_limit(
    client: httpx.AsyncClient,
) -> None:
    async def chunks():
        for _ in range(5):
            yield b"x" * 512

    response = await client.post("/upload", content=chunks())

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


async def test_the_real_application_applies_the_configured_limit() -> None:
    app = create_app(Settings(_env_file=None, max_request_bytes=2048))
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/query", content=b"x" * 4096)

    assert response.status_code == 413
