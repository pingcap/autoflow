import os
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis import Redis

from app.api.deps import get_db_session, optional_current_user
from app.api.routes import chat
from app.security import generation

from app.security.generation_limits import (
    GenerationLimiter,
    GenerationLimits,
    GenerationRateLimited,
    GenerationUnavailable,
)


@pytest.fixture
def redis_server():
    url = os.environ.get("AUTOFLOW_TEST_LOGIN_REDIS_URL")
    if not url:
        pytest.skip(
            "Set AUTOFLOW_TEST_LOGIN_REDIS_URL to an isolated Redis for quota tests"
        )
    with Redis.from_url(url, decode_responses=True) as client:
        yield client


def limiter(redis_server, **overrides):
    return GenerationLimiter(
        redis_server,
        "test-secret-" * 4,
        GenerationLimits(**overrides),
        namespace=uuid4().hex,
    )


def test_chat_and_recommendations_share_quota_and_release_slots(
    redis_server, monkeypatch
):
    service = limiter(redis_server, guest_per_day=3)
    monkeypatch.setattr(generation, "get_generation_limiter", lambda: service)
    conversation = uuid4()

    class ExampleFlow:
        def __init__(self, *, on_authorized, **kwargs):
            on_authorized(conversation)

        def chat(self):
            yield "example"

    monkeypatch.setattr(chat, "ChatFlow", ExampleFlow)
    monkeypatch.setattr(chat, "get_final_chat_result", lambda stream: list(stream))
    monkeypatch.setattr(
        chat,
        "recommendation_message",
        lambda *_: (SimpleNamespace(chat_id=conversation), True),
    )
    monkeypatch.setattr(chat, "read_chat_message_recommend_questions", lambda *_: None)

    def generate(*args, on_authorized, **kwargs):
        on_authorized()
        return ["Question?"]

    monkeypatch.setattr(chat, "get_chat_message_recommend_questions", generate)
    app = FastAPI()
    app.include_router(chat.router)
    app.dependency_overrides[get_db_session] = lambda: None
    app.dependency_overrides[optional_current_user] = lambda: None

    @app.middleware("http")
    async def example_identity(request, call_next):
        request.state.browser_id = "h2.example"
        return await call_next(request)

    with TestClient(app) as client:
        data = {"messages": [{"role": "user", "content": "Hello"}], "stream": False}
        assert client.post("/chats", json=data).json() == ["example"]
        response = client.post(
            "/chats", json={**data, "chat_id": str(conversation), "stream": True}
        )
        assert response.status_code == 200 and response.text == "example"
        url = "/chat-messages/1/recommended-questions"
        assert client.get(url).json() == []
        assert client.post(url + "?refresh=false").json() == ["Question?"]
        response = client.post(url)
        assert response.status_code == 429 and int(response.headers["retry-after"]) >= 1
        assert client.post("/chats", json=data).status_code == 429
        assert client.get(url).status_code == 200
    assert redis_server.hget(service.prefix + "global:day", "count") == "3"
    assert redis_server.zcard(service.prefix + "global:active") == 0


@pytest.mark.parametrize(
    ("error", "status"),
    [(GenerationRateLimited(7), 429), (GenerationUnavailable(), 503)],
)
def test_admission_errors_reach_the_caller(error, status, monkeypatch):
    from fastapi import HTTPException
    from starlette.requests import Request

    request = Request({"type": "http", "headers": [], "client": ("192.0.2.4", 1234)})
    request.state.browser_id = "h2.fixture"
    service = Mock()
    service.acquire.side_effect = error
    monkeypatch.setattr(generation, "get_generation_limiter", lambda: service)
    with pytest.raises(HTTPException) as failed:
        generation.GenerationScope(request, None).admit(uuid4())
    assert failed.value.status_code == status
    assert int(failed.value.headers["Retry-After"]) > 0
