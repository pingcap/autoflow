import asyncio
import logging
import secrets
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from fastapi_users.exceptions import UserNotExists
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, update
from sqlmodel.ext.asyncio.session import AsyncSession

from app.auth import users
from app.auth.schemas import UserCreate
from app.auth.users import UserManager, get_user_db_context
from app.models import ApiKey, User, UserSession
from app.security import login_limits
from tests.test_login_limits import api_client


def test_password_worker_keeps_running_slot_after_cancellation(monkeypatch):
    entered, queued, release = threading.Event(), threading.Event(), threading.Event()
    threads = []

    def hash_password(*args):
        threads.append(threading.get_ident())
        entered.set()
        if not release.wait(5):
            raise AssertionError("Test failed to release the password worker")
        return "fixture-hash"

    executor = users._password_workers
    submit = executor.submit
    count = 0

    def observed_submit(*args):
        nonlocal count
        future = submit(*args)
        count += 1
        if count == 2:
            queued.set()
        return future

    monkeypatch.setattr(executor, "submit", observed_submit)
    manager = UserManager(Mock())
    manager.get_by_email = AsyncMock(side_effect=UserNotExists)
    manager.password_helper = Mock(hash=hash_password)
    credentials = SimpleNamespace(
        username="fixture@example.com", password=secrets.token_urlsafe(24)
    )

    async def check():
        first = asyncio.create_task(manager.authenticate(credentials))
        second = None
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            second = asyncio.create_task(manager.authenticate(credentials))
            assert await asyncio.to_thread(queued.wait, 3)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            with pytest.raises(HTTPException) as exhausted:
                await manager.authenticate(credentials)
            assert (
                exhausted.value.status_code == 503
                and exhausted.value.headers["Retry-After"] == "1"
            )
            assert len(threads) == 1 and threads[0] != threading.get_ident()
        finally:
            release.set()
            if second:
                assert await second is None
        assert await manager.authenticate(credentials) is None
        assert len(set(threads)) == 1

    asyncio.run(check())


def test_hash_upgrade_cannot_overwrite_a_concurrent_reset(tmp_path):
    async def check():
        engine = create_async_engine(
            f"sqlite+aiosqlite:///{tmp_path / 'accounts.sqlite'}"
        )
        try:
            async with engine.begin() as conn:
                await conn.run_sync(
                    lambda c: SQLModel.metadata.create_all(
                        c,
                        tables=[
                            User.__table__,
                            UserSession.__table__,
                            ApiKey.__table__,
                        ],
                    )
                )
            async with AsyncSession(engine, expire_on_commit=False) as session:
                async with get_user_db_context(session) as db:
                    manager = UserManager(db)
                    account = await manager.create(
                        UserCreate(
                            email="fixture@example.com",
                            password=secrets.token_urlsafe(30),
                        )
                    )
                    current = manager.password_helper.hash(secrets.token_urlsafe(30))
                    async with AsyncSession(engine) as writer:
                        await writer.exec(
                            update(User)
                            .where(User.id == account.id)
                            .values(hashed_password=current)
                        )
                        await writer.commit()
                    assert not await db.upgrade_verified_password_hash(
                        account, "obsolete-replacement"
                    )
                    await session.refresh(account)
                    assert account.hashed_password == current
                    replacement = manager.password_helper.hash(
                        secrets.token_urlsafe(30)
                    )
                    assert await db.upgrade_verified_password_hash(account, replacement)
                    await session.refresh(account)
                    assert account.hashed_password == replacement
        finally:
            await engine.dispose()

    asyncio.run(check())


def test_attempt_audit_is_correlatable_without_submitted_identifiers(
    monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger=login_limits.__name__)
    decision = Mock(
        side_effect=[None, HTTPException(429, "limited"), HTTPException(503, "busy")]
    )
    monkeypatch.setattr(login_limits, "reserve_login", decision)
    manager = Mock(authenticate=AsyncMock(return_value=None))
    password = secrets.token_urlsafe(24)
    with api_client(manager) as client:
        for status, email in [
            (400, "user@example.com"),
            (429, "USER@example.com"),
            (503, "user@example.com"),
        ]:
            assert (
                client.post(
                    "/api/v1/auth/login", data={"username": email, "password": password}
                ).status_code
                == status
            )
    events = [
        r for r in caplog.records if getattr(r, "event", None) == "password_login"
    ]
    assert [r.status for r in events] == [400, 429, 503]
    assert (
        len({r.account_ref for r in events}) == len({r.source_ref for r in events}) == 1
    )
    for event in events:
        message = event.getMessage()
        assert event.account_ref in message and event.source_ref in message
        assert password not in message and "user@example.com" not in message.lower()
        assert event.account_ref != event.source_ref
