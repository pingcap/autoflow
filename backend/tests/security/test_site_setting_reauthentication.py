import asyncio
from datetime import UTC, datetime, timedelta
import secrets

import httpx
from fastapi import FastAPI
from fastapi_users.password import PasswordHelper
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel import SQLModel, Session, create_engine, select, update
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.redis_fixtures import redis_server as redis_server

from app.auth.session_strategy import session_token_digest
from app.api.main import api_router
from app.core.config import settings
from app.core.db import get_db_async_session, get_db_session
from app.models import User, UserSession
from app.models.site_setting import SiteSetting
from app.models.staff_action_log import StaffActionLog
from app.security import login_limits
from app.security.audit import AuditMiddleware
from app.site_settings import SiteSetting as settings_proxy


def test_edit_after_recent_password_login_is_attached_to_that_session(
    tmp_path, monkeypatch, redis_server
):
    monkeypatch.setattr(type(settings_proxy), "update_db_cache", lambda *a, **kw: None)
    monkeypatch.setattr(login_limits, "get_quota_redis", lambda: redis_server)
    asyncio.run(check_login_and_edit(tmp_path / "settings.db"))


async def check_login_and_edit(path):
    writer = create_engine(f"sqlite:///{path}")
    reader = create_async_engine(f"sqlite+aiosqlite:///{path}")
    sessions = async_sessionmaker(reader, class_=AsyncSession, expire_on_commit=False)
    SQLModel.metadata.create_all(
        writer,
        tables=[m.__table__ for m in (User, UserSession, SiteSetting, StaffActionLog)],
    )

    async def read_session():
        async with sessions() as db:
            yield db

    def write_session():
        with Session(writer) as db:
            yield db

    app = FastAPI()
    app.include_router(api_router)
    app.add_middleware(AuditMiddleware)
    app.dependency_overrides[get_db_async_session] = read_session
    app.dependency_overrides[get_db_session] = write_session
    password = secrets.token_urlsafe(32)
    email = "admin@example.com"
    try:
        with Session(writer) as db:
            user = User(
                email=email,
                hashed_password=PasswordHelper().hash(password),
                is_active=True,
                is_verified=True,
                is_superuser=True,
            )
            db.add(user)
            db.commit()
            user_id = user.id
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="https://site.example.test"
        ) as client:

            async def login():
                response = await client.post(
                    "/auth/login", data={"username": email, "password": password}
                )
                assert response.status_code in (200, 204)
                return client.cookies[settings.SESSION_COOKIE_NAME]

            initial = await login()
            endpoint = "/admin/site-settings/custom_js_button_label"
            with Session(writer) as db:
                db.exec(
                    update(UserSession)
                    .where(UserSession.token == session_token_digest(initial))
                    .values(created_at=datetime.now(UTC) - timedelta(minutes=11))
                )
                db.commit()
            denied = await client.put(endpoint, json={"value": "Pending label"})
            assert denied.status_code == 403
            assert denied.headers["X-Autoflow-Reauthentication"] == "required"
            with Session(writer) as db:
                assert db.exec(select(SiteSetting)).first() is None
            ordinary = await client.put(
                "/admin/site-settings/title", json={"value": "New title"}
            )
            assert ordinary.status_code == 204

            assert await login() != initial
            assert (
                await client.put(endpoint, json={"value": "New label"})
            ).status_code == 204
            with Session(writer) as db:
                entry = db.exec(
                    select(SiteSetting).where(
                        SiteSetting.name == "custom_js_button_label"
                    )
                ).one()
                audit = db.exec(
                    select(StaffActionLog).where(
                        StaffActionLog.target_identifier == "custom_js_button_label"
                    )
                ).one()
                assert entry.value == "New label"
                assert audit.actor_id == str(user_id) and audit.request_id
                assert audit.before == audit.after == {}
            # Logging in again never promotes a second browser's older session.
            client.cookies.clear()
            client.cookies.set(settings.SESSION_COOKIE_NAME, initial)
            assert (
                await client.put(endpoint, json={"value": "Later label"})
            ).status_code == 403
    finally:
        await reader.dispose()
        writer.dispose()
