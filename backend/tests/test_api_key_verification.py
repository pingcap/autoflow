import asyncio
import threading

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from app.auth import api_keys
from app.models import ApiKey, StaffActionLog, User


def test_invalid_format_avoids_database_and_derivation():
    manager = api_keys.ApiKeyManager()
    for value in (None, "", "ordinary-session-token", "ta-short"):
        assert asyncio.run(manager.get_active_user_by_raw_api_key(None, value)) is None


def test_issued_keys_keep_working_and_revocation_takes_effect(monkeypatch):
    async def run():
        db = create_async_engine("sqlite+aiosqlite://")
        try:
            async with db.begin() as conn:
                await conn.run_sync(
                    SQLModel.metadata.create_all,
                    tables=[User.__table__, ApiKey.__table__, StaffActionLog.__table__],
                )
            async with AsyncSession(db, expire_on_commit=False) as session:
                manager = api_keys.ApiKeyManager()
                owner = User(
                    email="owner@example.org",
                    hashed_password="fixture",
                    is_verified=True,
                )
                session.add(owner)
                await session.commit()
                record, raw = await manager.acreate_api_key(session, owner, "fixture")
                assert record.hashed_secret == api_keys.encrypt_api_key(raw)
                assert record.api_key_display == raw[:7] + "...." + raw[-3:]
                assert (
                    await manager.get_active_user_by_raw_api_key(session, raw) == owner
                )

                # The hint can be shared by multiple keys. Only the full digest authenticates.
                other_char = "a" if raw[10] != "a" else "b"
                same_hint = raw[:10] + other_char + raw[11:]
                assert (
                    await manager.get_active_user_by_raw_api_key(session, same_hint)
                    is None
                )
                owner.is_verified = False
                await session.commit()
                assert (
                    await manager.get_active_user_by_raw_api_key(session, raw) is None
                )
                owner.is_verified = True
                await session.commit()
                await manager.delete_api_key(session, owner, record.id)

                # The synchronous issuer and previously persisted hashes use
                # the same lookup format as the asynchronous issuer.
                _, legacy = await session.run_sync(
                    lambda sync: manager.create_api_key(sync, owner, "legacy fixture")
                )
                assert (
                    await manager.get_active_user_by_raw_api_key(session, legacy)
                    == owner
                )

                async def unexpected(_):
                    pytest.fail("A missing active candidate should skip key derivation")

                monkeypatch.setattr(api_keys, "derive_api_key", unexpected)
                assert (
                    await manager.get_active_user_by_raw_api_key(session, raw) is None
                )
                assert (
                    await manager.get_active_user_by_raw_api_key(
                        session, api_keys.generate_api_key()
                    )
                    is None
                )
        finally:
            await db.dispose()

    asyncio.run(run())


def test_cancelling_a_request_holds_capacity_until_the_worker_finishes(monkeypatch):
    started, finish = threading.Event(), threading.Event()
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(api_keys, "_hash_slots", slots)

    def derive(_):
        started.set()
        assert finish.wait(5)
        return "fixture-digest"

    monkeypatch.setattr(api_keys, "encrypt_api_key", derive)

    async def run():
        first = asyncio.create_task(api_keys.derive_api_key("fixture"))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            with pytest.raises(HTTPException) as busy:
                await api_keys.derive_api_key("fixture")
            assert busy.value.status_code == 503
            assert busy.value.headers["Retry-After"] == "1"
        finally:
            finish.set()
            # The worker's completion callback releases the last slot.
            assert await asyncio.to_thread(slots.acquire, True, 5)
            slots.release()
        assert await api_keys.derive_api_key("fixture") == "fixture-digest"

    asyncio.run(run())
