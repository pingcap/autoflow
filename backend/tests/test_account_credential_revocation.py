import asyncio
import secrets
from types import SimpleNamespace

import pytest
from fastapi_pagination import Params
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession
from fastapi_users_db_sqlmodel.access_token import SQLModelAccessTokenDatabaseAsync

from app.auth.api_keys import api_key_manager
from app.auth.db import RevokingUserDatabase
from app.auth.key_policy import ApiKeyGrant
from app.auth.users import UserManager, get_database_strategy, update_user_password
from app.models import ApiKey, StaffActionLog, User, UserSession


async def check_reset(*, fail_revoke=False, database_url="sqlite+aiosqlite://"):
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(
                lambda bind: SQLModel.metadata.create_all(
                    bind,
                    tables=[
                        User.__table__,
                        UserSession.__table__,
                        ApiKey.__table__,
                        StaffActionLog.__table__,
                    ],
                )
            )
        async with AsyncSession(engine, expire_on_commit=False) as session:
            manager = UserManager(RevokingUserDatabase(session, User))
            grant = ApiKeyGrant(scopes=["retrieve:chunks"], knowledge_base_ids=[1])
            strategy = get_database_strategy(
                SQLModelAccessTokenDatabaseAsync(session, UserSession)
            )
            owner, other = [
                User(
                    email=f"{secrets.token_hex(5)}@example.org",
                    hashed_password="fixture",
                    is_verified=True,
                    is_superuser=True,
                )
                for _ in range(2)
            ]
            session.add_all([owner, other])
            await session.commit()
            old_version = SimpleNamespace(id=owner.id, auth_version=owner.auth_version)
            owner_id = owner.id
            token = await strategy.write_token(owner)
            key, bearer = await api_key_manager.acreate_api_key(
                session, owner, "primary", grant
            )
            other_token = await strategy.write_token(other)
            _, other_key = await api_key_manager.acreate_api_key(
                session, other, "independent", grant
            )

            async with AsyncSession(engine, expire_on_commit=False) as writer:
                if fail_revoke:

                    def fail(_conn, _cursor, statement, *_args):
                        if statement.upper().startswith("UPDATE API_KEYS"):
                            raise RuntimeError("fixture failure")

                    event.listen(engine.sync_engine, "before_cursor_execute", fail)
                    try:
                        with pytest.raises(RuntimeError, match="fixture failure"):
                            await update_user_password(
                                writer, owner_id, secrets.token_urlsafe(24)
                            )
                    finally:
                        event.remove(engine.sync_engine, "before_cursor_execute", fail)
                    assert (await strategy.read_token(token, manager)).id == owner_id
                    assert (
                        await api_key_manager.get_active_user_by_raw_api_key(
                            session, bearer
                        )
                    ).id == owner_id
                    await session.refresh(owner)
                    assert (owner.auth_version, owner.hashed_password) == (0, "fixture")
                    return
                await update_user_password(writer, owner_id, secrets.token_urlsafe(24))

            # Start a new transaction after the writer commits; the ORM identity map survives.
            await session.commit()
            assert await strategy.read_token(token, manager) is None
            assert (
                await api_key_manager.get_active_user_by_raw_api_key(session, bearer)
                is None
            )
            assert (await strategy.read_token(other_token, manager)).id == other.id
            assert (
                await api_key_manager.get_active_user_by_raw_api_key(session, other_key)
            ).id == other.id

            late_token = await strategy.write_token(old_version)
            _, late_key = await api_key_manager.acreate_api_key(
                session, old_version, "in flight", grant
            )
            assert await strategy.read_token(late_token, manager) is None
            assert (
                await api_key_manager.get_active_user_by_raw_api_key(session, late_key)
                is None
            )
            await session.refresh(key)
            assert not key.is_active
            await session.refresh(owner)
            assert owner.auth_version == 1
            assert not (
                await api_key_manager.list_api_keys(session, owner, Params())
            ).items
            assert (
                await strategy.read_token(await strategy.write_token(owner), manager)
            ).id == owner_id
            _, fresh = await api_key_manager.acreate_api_key(
                session, owner, "new credentials", grant
            )
            assert (
                await api_key_manager.get_active_user_by_raw_api_key(session, fresh)
            ).id == owner_id
    finally:
        await engine.dispose()


def test_reset_retires_only_the_target_accounts_current_and_in_flight_credentials():
    asyncio.run(check_reset())


def test_reset_rolls_back_if_key_revocation_fails():
    asyncio.run(check_reset(fail_revoke=True))
