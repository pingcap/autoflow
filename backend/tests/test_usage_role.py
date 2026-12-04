import json
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi_users.password import PasswordHelper
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from app.api.admin_routes import stats, user as admin_user
from app.api.routes import api_key, user
from app.auth.api_keys import api_key_manager
from app.auth.key_policy import ApiKeyGrant
from app.auth.users import auth_backend, fastapi_users
from app.core.config import AdminRole, Settings, settings
from app.core.db import get_db_async_session, get_db_session
from app.models import ApiKey, StaffActionLog, User, UserSession


@pytest.mark.asyncio
async def test_session_can_read_only_the_granted_reports(monkeypatch):
    db = create_async_engine("sqlite+aiosqlite://")
    try:
        async with db.begin() as connection:
            await connection.run_sync(
                SQLModel.metadata.create_all,
                tables=[
                    m.__table__ for m in (User, UserSession, ApiKey, StaffActionLog)
                ],
            )

        password = "local-test-password"
        password_hash = PasswordHelper().hash(password)
        async with AsyncSession(db, expire_on_commit=False) as session:
            analyst = User(
                email="analyst@example.org",
                hashed_password=password_hash,
                is_verified=True,
            )
            admin = User(
                email="admin@example.org",
                hashed_password=password_hash,
                is_verified=True,
                is_superuser=True,
            )
            session.add_all([analyst, admin])
            await session.commit()
            _, bearer = await api_key_manager.acreate_api_key(
                session,
                analyst,
                "fixture",
                ApiKeyGrant(scopes=["chat:write"], chat_engine_ids=[1]),
            )

        async def database_session():
            async with AsyncSession(db, expire_on_commit=False) as session:
                yield session

        app = FastAPI()
        app.include_router(fastapi_users.get_auth_router(auth_backend), prefix="/auth")
        for router in (user.router, api_key.router, stats.router, admin_user.router):
            app.include_router(router)
        app.dependency_overrides[get_db_async_session] = database_session
        app.dependency_overrides[get_db_session] = lambda: None
        days = {"start_date": "2025-01-01", "end_date": "2025-01-02"}
        user_counts = [{"date": "2025-01-01", "user": 2, "anonymous": 1}]
        source_counts = [{"date": "2025-01-01", "https://example.org": 3}]
        monkeypatch.setattr(
            stats.chat_repo, "chat_trend_by_user", Mock(return_value=user_counts)
        )
        monkeypatch.setattr(
            stats.chat_repo, "chat_trend_by_origin", Mock(return_value=source_counts)
        )
        reports = {"chat-user": user_counts, "chat-origin": source_counts}
        grants = {}
        monkeypatch.setattr(settings, "ADMIN_ROLE_GRANTS", grants)

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="https://test.local"
        ) as client:

            async def login(account):
                client.cookies.clear()
                result = await client.post(
                    "/auth/login",
                    data={"username": account.email, "password": password},
                )
                assert result.is_success

            async def check_reports(status):
                for report, counts in reports.items():
                    response = await client.get(
                        f"/admin/stats/trend/{report}", params=days
                    )
                    assert response.status_code == status
                    if status == 200:
                        assert response.headers["cache-control"] == "private, no-store"
                        assert response.json() == {**days, "values": counts}

            await check_reports(401)
            await login(analyst)
            await check_reports(403)
            assert (await client.get("/users/me")).json()["admin_roles"] == []
            grants[analyst.id] = frozenset({AdminRole.USAGE_ANALYST})
            profile = await client.get("/users/me")
            assert profile.headers["cache-control"] == "private, no-store"
            assert profile.json()["admin_roles"] == ["usage_analyst"]
            assert profile.json()["is_superuser"] is False
            await check_reports(200)
            assert (await client.get("/api-keys")).status_code == 403
            assert (await client.get("/admin/users/search")).status_code == 403

            client.cookies.clear()
            client.headers["Authorization"] = f"Bearer {bearer}"
            assert (await client.get("/users/me")).status_code == 403
            await check_reports(401)
            del client.headers["Authorization"]
            await login(admin)
            await check_reports(200)
            await login(analyst)
            grants.clear()
            await check_reports(403)
            assert (await client.get("/users/me")).json()["admin_roles"] == []
    finally:
        await db.dispose()


def test_environment_grants_are_addressed_to_specific_accounts(monkeypatch):
    user_id = uuid4()
    monkeypatch.setenv(
        "ADMIN_ROLE_GRANTS", json.dumps({str(user_id): ["usage_analyst"]})
    )
    assert Settings().ADMIN_ROLE_GRANTS == {
        user_id: frozenset({AdminRole.USAGE_ANALYST})
    }
    for invalid in ({"*": ["usage_analyst"]}, {str(user_id): ["admin"]}):
        monkeypatch.setenv("ADMIN_ROLE_GRANTS", json.dumps(invalid))
        with pytest.raises(ValidationError):
            Settings()
