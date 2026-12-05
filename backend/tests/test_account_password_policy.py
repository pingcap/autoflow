import asyncio
import secrets
from types import SimpleNamespace
from unittest.mock import AsyncMock

import click
import pytest
from fastapi_users.exceptions import InvalidPasswordException
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy.ext.asyncio import create_async_engine

import bootstrap
from app.auth.passwords import PASSWORD_REQUIREMENT, valid_new_password
from app.auth.schemas import UserCreate, UserUpdate
from app.auth.users import UserManager, get_user_db_context
from app.models import ApiKey, User, UserSession


@pytest.mark.parametrize(
    "value,allowed",
    [
        ("x" * 15, False),
        ("a" * 15 + "界", True),
        (" " * 16, False),
        (" " + "界" * 14 + " ", True),
        ("界" * 1024, True),
        ("界" * 1025, False),
    ],
)
def test_bootstrap_and_manager_use_the_same_policy(value, allowed):
    assert valid_new_password(value) is allowed
    manager = UserManager(AsyncMock())
    account = UserCreate(email="fixture@example.com", password=value)
    if allowed:
        assert bootstrap.require_password(value) == value
        asyncio.run(manager.validate_password(value, account))
    else:
        with pytest.raises(click.ClickException) as cli:
            bootstrap.require_password(value)
        with pytest.raises(InvalidPasswordException) as model:
            asyncio.run(manager.validate_password(value, account))
        assert str(cli.value) == model.value.reason == PASSWORD_REQUIREMENT


def test_account_create_change_and_existing_short_login():
    async def check():
        engine = create_async_engine("sqlite+aiosqlite://")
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
                async with get_user_db_context(session) as user_db:
                    manager = UserManager(user_db)
                    email = "fixture@example.com"
                    short = secrets.token_hex(5)
                    with pytest.raises(InvalidPasswordException):
                        await manager.create(UserCreate(email=email, password=short))
                    account = await manager.create(
                        UserCreate(email=email, password=secrets.token_urlsafe(36))
                    )
                    with pytest.raises(InvalidPasswordException):
                        await manager.update(UserUpdate(password=short), account)
                    # An existing credential stays usable until explicitly replaced.
                    account.hashed_password = manager.password_helper.hash(short)
                    await session.commit()
                    credentials = SimpleNamespace(username=email, password=short)
                    assert (await manager.authenticate(credentials)).id == account.id
                    replacement = secrets.token_urlsafe(36)
                    await manager.update(UserUpdate(password=replacement), account)
                    assert await manager.authenticate(credentials) is None
                    credentials.password = replacement
                    assert (await manager.authenticate(credentials)).id == account.id
        finally:
            await engine.dispose()

    asyncio.run(check())
