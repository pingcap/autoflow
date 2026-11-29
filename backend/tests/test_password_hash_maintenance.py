import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from app.auth.db import RevokingUserDatabase
from app.auth.users import UserManager
from app.models import User


async def verify_storage(database_url):
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(User.__table__.create)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            user = User(
                email="member@example.test",
                hashed_password="fixture-old-format",
                auth_version=4,
            )
            session.add(user)
            await session.commit()
            db = RevokingUserDatabase(session, User)
            assert await db.upgrade_verified_password_hash(user, "fixture-new-format")
            await session.refresh(user)
            assert (user.hashed_password, user.auth_version) == (
                "fixture-new-format",
                4,
            )
            old_snapshot = SimpleNamespace(
                id=user.id, hashed_password="fixture-old-format", auth_version=4
            )
            assert not await db.upgrade_verified_password_hash(
                old_snapshot, "fixture-obsolete"
            )
            old_version = SimpleNamespace(
                id=user.id, hashed_password=user.hashed_password, auth_version=3
            )
            assert not await db.upgrade_verified_password_hash(
                old_version, "fixture-obsolete"
            )
            await session.refresh(user)
            assert (user.hashed_password, user.auth_version) == (
                "fixture-new-format",
                4,
            )
    finally:
        await engine.dispose()


def test_hash_maintenance_preserves_the_current_credential_version():
    asyncio.run(verify_storage("sqlite+aiosqlite://"))


@pytest.mark.parametrize(
    "known,verified,replacement,current,success",
    [
        (False, False, None, False, False),
        (True, False, None, True, False),
        (True, True, None, True, True),
        (True, True, "new-format", True, True),
        (True, True, "new-format", False, False),
    ],
)
def test_login_applies_hash_maintenance_only_after_verification(
    known, verified, replacement, current, success
):
    user = SimpleNamespace(hashed_password="old-format")
    db = AsyncMock()
    db.get_by_email.return_value = user if known else None
    db.upgrade_verified_password_hash.return_value = current
    helper = Mock()
    helper.verify_and_update.return_value = (verified, replacement)
    manager = UserManager(db, password_helper=helper)
    credentials = SimpleNamespace(
        username="member@example.test", password="fixture-password"
    )
    result = asyncio.run(manager.authenticate(credentials))
    assert result is (user if success else None)
    if known:
        helper.verify_and_update.assert_called_once_with(
            credentials.password, user.hashed_password
        )
    else:
        helper.hash.assert_called_once_with(credentials.password)
    if known and verified and replacement:
        db.upgrade_verified_password_hash.assert_awaited_once_with(user, replacement)
    else:
        db.upgrade_verified_password_hash.assert_not_awaited()
    db.update.assert_not_awaited()
