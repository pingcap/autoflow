from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from tests.redis_fixtures import redis_server as redis_server

from app.api.main import api_router
from app.auth.users import get_user_manager
from app.core.config import settings
from app.core.db import get_db_async_session
from app.security import login_limits


@pytest.fixture
def client_and_manager(monkeypatch, redis_server):
    namespace = uuid4().hex
    monkeypatch.setattr(settings, "GENERATION_QUOTA_NAMESPACE", namespace)
    monkeypatch.setattr(login_limits, "get_quota_redis", lambda: redis_server)
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    manager = Mock(authenticate=AsyncMock(return_value=None))
    app.dependency_overrides[get_user_manager] = lambda: manager
    app.dependency_overrides[get_db_async_session] = lambda: None
    with TestClient(app, client=("192.0.2.4", 35000)) as client:
        yield client, manager, "af:login:{" + namespace + "}:v1:"


def test_exhausted_account_reservation_precedes_password_verification(
    client_and_manager, redis_server
):
    client, manager, prefix = client_and_manager
    path = "/api/v1/auth/login"
    data = {"username": "member@example.com", "password": "synthetic-attempt"}
    assert client.post(path, data=data).status_code == 400
    (account_key,) = redis_server.scan_iter(prefix + "account:*")
    (ip_key,) = redis_server.scan_iter(prefix + "ip:*")
    assert all("member" not in k and "192.0.2." not in k for k in (account_key, ip_key))
    redis_server.set(account_key, 10, px=45000)
    limited = client.post(path, data={**data, "username": "Member@Example.Com"})
    assert limited.status_code == 429 and 1 <= int(limited.headers["retry-after"]) <= 45
    assert manager.authenticate.await_count == 1
    assert redis_server.get(ip_key) == "1"
    assert 0 < redis_server.pttl(account_key) <= 45000
    assert (
        client.post(path, data={**data, "username": "other@example.com"}).status_code
        == 400
    )
    # A new source uses the same shared account counter.
    with pytest.raises(HTTPException) as limited:
        login_limits.reserve_login("member@example.com", "192.0.2.5")
    assert limited.value.status_code == 429


def test_source_limit_and_store_outage_leave_logout_available(
    client_and_manager, monkeypatch, redis_server
):
    client, manager, prefix = client_and_manager
    data = {"username": "member@example.com", "password": "synthetic-attempt"}
    assert client.post("/api/v1/auth/login", data=data).status_code == 400
    (ip_key,) = redis_server.scan_iter(prefix + "ip:*")
    redis_server.set(ip_key, 60, ex=20)
    assert (
        client.post(
            "/api/v1/auth/login", data={**data, "username": "other@example.com"}
        ).status_code
        == 429
    )
    assert len(list(redis_server.scan_iter(prefix + "account:*"))) == 1
    broken = Mock()
    broken.eval.side_effect = RedisConnectionError()
    monkeypatch.setattr(login_limits, "get_quota_redis", lambda: broken)
    response = client.post("/api/v1/auth/login", data=data)
    assert response.status_code == 503 and response.headers["retry-after"] == "5"
    assert manager.authenticate.await_count == 1
    assert client.post("/api/v1/auth/logout").status_code == 401
    broken.eval.assert_called_once()
