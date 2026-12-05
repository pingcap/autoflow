import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from redis import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from app.logger import RequestDiagnosticFormatter
from app.api.main import api_router
from app.auth.users import get_user_manager
from app.core.config import settings
from app.core.db import get_db_async_session
from app.security import login_limits


def api_client(manager):
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.dependency_overrides[get_user_manager] = lambda: manager
    app.dependency_overrides[get_db_async_session] = lambda: None
    return TestClient(app)


@pytest.fixture
def password_login():
    return {"username": "member@example.com", "password": secrets.token_urlsafe(24)}


def test_unavailable_store_stops_password_verification_and_permits_logout(
    monkeypatch, password_login
):
    store = Mock()
    store.eval.side_effect = RedisConnectionError()
    monkeypatch.setattr(login_limits, "get_login_redis", lambda: store)
    manager = Mock(authenticate=AsyncMock(return_value=None))
    with api_client(manager) as client:
        response = client.post("/api/v1/auth/login", data=password_login)
        assert response.status_code == 503 and response.headers["retry-after"] == "5"
        assert client.post("/api/v1/auth/logout").status_code == 401
    store.eval.assert_called_once()
    manager.authenticate.assert_not_awaited()


def test_forwarded_header_is_not_an_independent_identity(monkeypatch, password_login):
    admission = Mock()
    monkeypatch.setattr(login_limits, "reserve_login", admission)
    manager = Mock(authenticate=AsyncMock(return_value=None))
    with api_client(manager) as client:
        for source in ("192.0.2.10", "192.0.2.20"):
            response = client.post(
                "/api/v1/auth/login",
                data=password_login,
                headers={"X-Forwarded-For": source},
            )
            assert response.status_code == 400
    peers = [call.args[1] for call in admission.call_args_list]
    assert (
        len(peers) == 2
        and peers[0] == peers[1]
        and peers[0] not in {"192.0.2.10", "192.0.2.20"}
    )


@pytest.mark.parametrize(
    ("peer", "bucket"),
    [
        ("192.0.2.10", "192.0.2.10"),
        ("::ffff:192.0.2.10", "192.0.2.10"),
        ("2001:db8:1:2::5", "2001:db8:1:2::/64"),
        ("unavailable", "unknown"),
    ],
)
def test_address_buckets(peer, bucket):
    assert login_limits.ip_bucket(peer) == bucket


@pytest.fixture
def redis_store(monkeypatch):
    url = os.getenv("AUTOFLOW_TEST_LOGIN_REDIS_URL")
    if not url:
        pytest.skip("Set AUTOFLOW_TEST_LOGIN_REDIS_URL to an isolated Redis instance")
    store = Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
    monkeypatch.setattr(settings, "SECRET_KEY", SecretStr(secrets.token_urlsafe(32)))
    monkeypatch.setattr(login_limits, "get_login_redis", lambda: store)
    try:
        yield store
    finally:
        store.close()


def test_two_api_replicas_share_account_limit(redis_store, password_login, caplog):
    caplog.set_level(logging.INFO, logger=login_limits.__name__)
    manager = Mock(authenticate=AsyncMock(return_value=None))
    with api_client(manager) as first, api_client(manager) as second:
        for _ in range(10):
            assert (
                first.post("/api/v1/auth/login", data=password_login).status_code == 400
            )
        other_case = dict(password_login, username=password_login["username"].upper())
        rejected = second.post("/api/v1/auth/login", data=other_case)
        assert (
            rejected.status_code == 429
            and 1 <= int(rejected.headers["retry-after"]) <= 60
        )
        assert manager.authenticate.await_count == 10
        assert (
            second.post(
                "/api/v1/auth/login",
                data=dict(password_login, username="other@example.com"),
            ).status_code
            == 400
        )

        events = [
            r for r in caplog.records if getattr(r, "event", None) == "password_login"
        ]
        assert [r.status for r in events] == [400] * 10 + [429, 400]
        formatter = RequestDiagnosticFormatter("%(message)s")
        for record in events:
            assert formatter.format(record) == (
                f"password_login status={record.status} account_ref={record.account_ref} "
                f"source_ref={record.source_ref}"
            )
        assert events[0].account_ref == events[10].account_ref != events[-1].account_ref


def test_atomic_admission_and_expiry(redis_store, monkeypatch):
    recorded = []
    original = redis_store.eval

    def evaluate(script, count, account, peer, *limits):
        recorded.append((account, peer))
        return original(script, count, account, peer, *limits)

    monkeypatch.setattr(redis_store, "eval", evaluate)

    def attempt(i):
        try:
            login_limits.reserve_login("member@example.com", "192.0.2.10")
            return 200
        except HTTPException as error:
            return error.status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(attempt, range(16)))
    assert outcomes.count(200) == 10 and outcomes.count(429) == 6
    ((account, peer),) = set(recorded)
    assert "member" not in account and "192.0.2.10" not in peer
    assert redis_store.mget(account, peer) == [b"10", b"10"]
    assert 0 < redis_store.pttl(account) <= 60_000
    redis_store.pexpire(account, 0)
    login_limits.reserve_login("member@example.com", "192.0.2.10")
    assert redis_store.mget(account, peer) == [b"1", b"11"]
    redis_store.set(peer, 60, px=30_000)
    with pytest.raises(HTTPException) as rejected:
        login_limits.reserve_login("member@example.com", "192.0.2.10")
    assert rejected.value.status_code == 429
    assert 0 < redis_store.pttl(peer) <= 30_000
    assert redis_store.get(account) == b"1"


def test_existing_cookie_can_sign_out_during_an_admission_store_outage(
    redis_store, monkeypatch, tmp_path, password_login, caplog
):
    import asyncio
    from fastapi import FastAPI
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import NullPool
    from sqlmodel import SQLModel
    from sqlmodel.ext.asyncio.session import AsyncSession

    from app.auth.schemas import UserCreate
    from app.auth.users import UserManager, get_user_db_context
    from app.models import ApiKey, User, UserSession

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'users.sqlite'}", poolclass=NullPool
    )

    async def database():
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session

    async def create_account():
        async with engine.begin() as connection:
            await connection.run_sync(
                lambda c: SQLModel.metadata.create_all(
                    c, tables=[User.__table__, UserSession.__table__, ApiKey.__table__]
                )
            )
        async with AsyncSession(engine, expire_on_commit=False) as session:
            async with get_user_db_context(session) as users:
                await UserManager(users).create(
                    UserCreate(
                        email=password_login["username"],
                        password=password_login["password"],
                        is_verified=True,
                    )
                )

    caplog.set_level(logging.INFO, logger=login_limits.__name__)
    asyncio.run(create_account())
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.dependency_overrides[get_db_async_session] = database
    try:
        with TestClient(app, base_url="https://example.test") as client:
            signed_in = client.post("/api/v1/auth/login", data=password_login)
            assert signed_in.status_code == 204 and client.cookies.get(
                settings.SESSION_COOKIE_NAME
            )
            broken = Mock()
            broken.eval.side_effect = RedisConnectionError()
            monkeypatch.setattr(login_limits, "get_login_redis", lambda: broken)
            assert (
                client.post("/api/v1/auth/login", data=password_login).status_code
                == 503
            )
            assert client.post("/api/v1/auth/logout").status_code == 204
            assert client.post("/api/v1/auth/logout").status_code == 401
            broken.eval.assert_called_once()
            events = [
                record
                for record in caplog.records
                if getattr(record, "event", None) == "password_login"
            ]
            assert [record.status for record in events] == [204, 503]

            formatter = RequestDiagnosticFormatter("%(message)s")
            account = login_limits.login_ref(
                "account", password_login["username"].strip().casefold()
            )
            for record in events:
                assert formatter.format(record) == (
                    f"password_login status={record.status} account_ref={account} "
                    f"source_ref={record.source_ref}"
                )
            assert events[0].source_ref == events[1].source_ref
    finally:
        asyncio.run(engine.dispose())
