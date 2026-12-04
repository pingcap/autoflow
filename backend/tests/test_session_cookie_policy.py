import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from fastapi_users_db_sqlmodel import SQLModelUserDatabaseAsync
from fastapi_users_db_sqlmodel.access_token import SQLModelAccessTokenDatabaseAsync
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from app.auth import users
from app.auth.session_strategy import session_token_digest
from app.core.config import Settings
from app.models import User, UserSession


def test_login_cookie_and_server_default(monkeypatch):
    monkeypatch.delenv("SESSION_COOKIE_MAX_AGE", raising=False)
    monkeypatch.delenv("SESSION_COOKIE_SECURE", raising=False)
    config = Settings(_env_file=None)
    assert config.SESSION_COOKIE_MAX_AGE == 86400
    assert config.SESSION_COOKIE_SECURE is True
    response = asyncio.run(users.cookie_transport.get_login_response("fixture"))
    header = response.headers["set-cookie"]
    assert ("Secure" in header) == users.settings.SESSION_COOKIE_SECURE
    assert "HttpOnly" in header
    assert f"Max-Age={users.settings.SESSION_COOKIE_MAX_AGE};" in header


@pytest.mark.parametrize("environment", ["production", "staging"])
def test_secure_cookies_required_in_deployment(environment):
    with pytest.raises(ValidationError, match="Secure cookies are required"):
        Settings(_env_file=None, ENVIRONMENT=environment, SESSION_COOKIE_SECURE=False)


def test_local_http_and_explicit_lifetime():
    config = Settings(
        _env_file=None,
        ENVIRONMENT="local",
        SESSION_COOKIE_SECURE=False,
        SESSION_COOKIE_MAX_AGE=7200,
    )
    assert (
        config.SESSION_COOKIE_MAX_AGE == 7200 and config.SESSION_COOKIE_SECURE is False
    )


@pytest.mark.parametrize("lifetime", [0, 59, 90 * 86400 + 1])
def test_out_of_range_lifetime_is_rejected(lifetime):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, SESSION_COOKIE_MAX_AGE=lifetime)


def test_database_session_cutoff_uses_configured_lifetime(monkeypatch):
    lifetime = 7200
    monkeypatch.setattr(users.settings, "SESSION_COOKIE_MAX_AGE", lifetime)

    async def check():
        engine = create_async_engine("sqlite+aiosqlite://")
        try:
            async with engine.begin() as connection:
                await connection.run_sync(
                    lambda conn: SQLModel.metadata.create_all(
                        conn, tables=[User.__table__, UserSession.__table__]
                    )
                )
            async with AsyncSession(engine, expire_on_commit=False) as session:
                account = User(
                    email="fixture@example.com",
                    hashed_password="unused",
                    is_verified=True,
                )
                session.add(account)
                await session.commit()
                manager = users.UserManager(SQLModelUserDatabaseAsync(session, User))
                strategy = users.get_database_strategy(
                    SQLModelAccessTokenDatabaseAsync(session, UserSession)
                )
                assert strategy.lifetime_seconds == lifetime
                current = await strategy.write_token(account)
                old = await strategy.write_token(account)
                stored = set(
                    (await session.execute(select(UserSession.token))).scalars()
                )
                assert stored == {
                    session_token_digest(current),
                    session_token_digest(old),
                }
                assert (
                    await strategy.read_token(session_token_digest(current), manager)
                    is None
                )
                await session.execute(
                    update(UserSession)
                    .where(UserSession.token == session_token_digest(old))
                    .values(
                        created_at=datetime.now(UTC) - timedelta(seconds=lifetime + 60)
                    )
                )
                await session.commit()
                assert (await strategy.read_token(current, manager)).id == account.id
                assert await strategy.read_token(old, manager) is None
                await strategy.destroy_token(current, account)
                assert await strategy.read_token(current, manager) is None
                assert (
                    await session.get(UserSession, session_token_digest(old))
                    is not None
                )
        finally:
            await engine.dispose()

    asyncio.run(check())
