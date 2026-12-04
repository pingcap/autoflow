import os
from types import SimpleNamespace
from unittest.mock import Mock
from concurrent.futures import ThreadPoolExecutor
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
    RELEASE,
    ip_bucket,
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


def acquire(
    service, actor="user:1", peer="192.0.2.1", resource=None, authenticated=True
):
    return service.acquire(
        actor=actor, client_ip=peer, resource=resource, authenticated=authenticated
    )


def test_atomic_admission_across_workers_never_oversubscribes(redis_server):
    service = limiter(redis_server, global_concurrent=4)
    other_worker = GenerationLimiter(
        redis_server,
        "test-secret-" * 4,
        service.limits,
        namespace=service.prefix.split("{")[1].split("}")[0],
    )

    def attempt(index):
        try:
            return acquire(
                service if index % 2 else other_worker, actor=f"user:{index}"
            )
        except GenerationRateLimited:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        admitted = [lease for lease in pool.map(attempt, range(12)) if lease]
    assert len(admitted) == 4
    assert redis_server.zcard(service.prefix + "global:active") == 4
    assert redis_server.hget(service.prefix + "global:day", "count") == "4"
    for lease in admitted:
        lease.close()
    assert redis_server.zcard(service.prefix + "global:active") == 0
    acquire(service).close()


def test_account_budget_cannot_reset_by_changing_ip_or_browser(redis_server):
    service = limiter(redis_server, user_per_day=2)
    acquire(service).close()
    acquire(service, peer="192.0.2.2").close()
    with pytest.raises(GenerationRateLimited) as error:
        acquire(service, peer="192.0.2.3")
    assert error.value.retry_after > 0
    acquire(service, actor="user:2").close()


def test_guest_reset_still_hits_ip_budget_and_global_budget(redis_server):
    service = limiter(redis_server, ip_per_day=2, global_per_day=3)
    for index in range(2):
        acquire(service, actor=f"guest:{index}", authenticated=False).close()
    with pytest.raises(GenerationRateLimited):
        acquire(service, actor="guest:new", authenticated=False)
    acquire(service, actor="guest:next", peer="192.0.2.2", authenticated=False).close()
    with pytest.raises(GenerationRateLimited):
        acquire(service, actor="guest:last", peer="192.0.2.3", authenticated=False)


def test_resource_lock_and_expired_owner_cannot_release_successor(redis_server):
    service = limiter(redis_server)
    old = acquire(service, resource="chat:123")
    with pytest.raises(GenerationRateLimited):
        acquire(service, resource="chat:123")
    # Simulate expiration while the first worker is suspended.
    for key in old.keys[6:9]:
        redis_server.zadd(key, {old.token: 0})
    redis_server.delete(old.keys[9])
    new = acquire(service, resource="chat:123")
    redis_server.eval(RELEASE, 4, *old.keys[6:], old.token)
    assert redis_server.get(new.keys[9]) == new.token
    assert redis_server.zscore(new.keys[6], new.token) is not None
    assert all(redis_server.pttl(key) > 0 for key in new.keys)
    new.close()


def test_window_rollover_and_rejected_admission_do_not_charge_other_budgets(
    redis_server,
):
    service = limiter(redis_server, user_per_minute=1)
    lease = acquire(service)
    lease.close()
    with pytest.raises(GenerationRateLimited):
        acquire(service)
    assert redis_server.hget(lease.keys[1], "count") == "1"
    redis_server.hset(lease.keys[2], "bucket", -1)
    acquire(service).close()
    assert redis_server.hget(lease.keys[2], "count") == "1"
    assert redis_server.hget(lease.keys[1], "count") == "2"
    assert all("192.0.2.1" not in key and "user:1" not in key for key in lease.keys)


def test_unavailable_redis_never_grants_work():
    client = Redis(
        unix_socket_path="/does-not-exist-autoflow-security.sock", socket_timeout=0.1
    )
    with pytest.raises(GenerationUnavailable, match="temporarily unavailable"):
        acquire(limiter(client))
    client.close()


def test_ipv6_privacy_addresses_share_network_budget():
    assert ip_bucket("2001:db8:1234:5678::1") == ip_bucket("2001:db8:1234:5678::ffff")
    assert ip_bucket("::ffff:192.0.2.1") == ip_bucket("192.0.2.1")
    assert ip_bucket("bad-address") == "unknown"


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

    request = Request({"type": "http", "client": ("192.0.2.4", 1234)})
    request.state.browser_id = "h2.fixture"
    service = Mock()
    service.acquire.side_effect = error
    monkeypatch.setattr(generation, "get_generation_limiter", lambda: service)
    with pytest.raises(HTTPException) as failed:
        generation.GenerationAdmission(request, None).admit(uuid4())
    assert failed.value.status_code == status
    assert int(failed.value.headers["Retry-After"]) > 0
