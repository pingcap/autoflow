import asyncio
from datetime import UTC
from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.auth.api_keys import api_key_manager
from app.auth.db import RevokingUserDatabase
from app.auth.key_policy import ApiKeyGrant
from app.models import ApiKey, StaffActionLog, User, UserSession


async def check_history_failure_and_reset(database_url="sqlite+aiosqlite://"):
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(
                SQLModel.metadata.create_all,
                tables=[
                    User.__table__,
                    UserSession.__table__,
                    ApiKey.__table__,
                    StaffActionLog.__table__,
                ],
            )
        async with AsyncSession(engine, expire_on_commit=False) as session:
            owner = User(
                email=f"{uuid4().hex}@example.org",
                hashed_password="fixture",
                is_verified=True,
            )
            peer = User(
                email=f"{uuid4().hex}@example.org",
                hashed_password="fixture",
                is_verified=True,
            )
            session.add_all([owner, peer])
            await session.commit()
            owner_id, peer_id = owner.id, peer.id
            grant = ApiKeyGrant(scopes=["chat:write"], chat_engine_ids=[1])
            key, _ = await api_key_manager.acreate_api_key(
                session, owner, "fixture", grant
            )
            key_id = key.id
            expiry = key.expires_at.replace(tzinfo=UTC).isoformat()

            def unavailable(_mapper, _conn, _row):
                raise RuntimeError("audit unavailable")

            event.listen(StaffActionLog, "before_insert", unavailable)
            try:
                with pytest.raises(RuntimeError, match="audit unavailable"):
                    await api_key_manager.delete_api_key(session, owner, key_id)
                await session.refresh(owner)
                with pytest.raises(RuntimeError, match="audit unavailable"):
                    await api_key_manager.acreate_api_key(
                        session, owner, "unsaved", grant
                    )
                await session.refresh(owner)
                with pytest.raises(RuntimeError, match="audit unavailable"):
                    await session.run_sync(
                        api_key_manager.create_api_key, owner, "unsaved", grant
                    )
                await session.refresh(owner)
                with pytest.raises(RuntimeError, match="audit unavailable"):
                    await RevokingUserDatabase(session, User).update(
                        owner, {"is_verified": False}
                    )
            finally:
                event.remove(StaffActionLog, "before_insert", unavailable)

            await session.refresh(owner)
            assert owner.is_verified and owner.auth_version == 0
            assert (await session.get(ApiKey, key_id)).is_active
            assert (
                await session.exec(select(ApiKey.id).where(ApiKey.user_id == owner_id))
            ).all() == [key_id]

            # Include credentials that predate the audit trail and span multiple batches.
            old_rows = [
                ApiKey(
                    user_id=account_id,
                    description="legacy fixture",
                    api_key_display="fixture",
                    hashed_secret=uuid4().hex,
                )
                for account_id in [owner_id] * 259 + [peer_id]
            ]
            session.add_all(old_rows)
            await session.commit()
            issued_ids = {key_id, *(row.id for row in old_rows[:-1])}
            await RevokingUserDatabase(session, User).update(
                owner, {"is_verified": False}
            )
            await RevokingUserDatabase(session, User).update(
                owner, {"is_verified": True}
            )
            history = (
                await session.exec(
                    select(StaffActionLog)
                    .where(
                        StaffActionLog.target_type == "api_keys",
                        StaffActionLog.target_id.in_(issued_ids),
                    )
                    .order_by(StaffActionLog.id)
                )
            ).all()
            assert history[0].action == "issue_api_key"
            assert history[0].after == {
                "owner_id": str(owner_id),
                "source": "application",
                "account_credential_version": 0,
                "permission_mode": "scoped",
                "scopes": ["chat:write"],
                "knowledge_base_ids": [],
                "chat_engine_ids": [1],
                "expires_at": expiry,
            }
            revoked = history[1:]
            assert len(revoked) == len(issued_ids)
            assert {row.target_id for row in revoked} == issued_ids
            assert all(
                row.action == "revoke_api_key"
                and row.before == {}
                and row.after
                == {
                    "owner_id": str(owner_id),
                    "source": "account_credentials_changed",
                }
                for row in revoked
            )
            await session.refresh(old_rows[-1])
            assert old_rows[-1].is_active
    finally:
        await engine.dispose()


def test_key_history_failure_and_account_reset():
    asyncio.run(check_history_failure_and_reset())
