import asyncio
from datetime import UTC, datetime
from uuid import UUID

from fastapi import FastAPI
from fastapi_users.password import PasswordHelper
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.api.routes import api_key, user
from app.auth.users import auth_backend, fastapi_users
from app.core.db import get_db_async_session
from app.security.audit import AuditMiddleware
from app.models import ApiKey, StaffActionLog, User, UserSession


def test_key_management_requires_an_administrator_session():
    async def run():
        db = create_async_engine("sqlite+aiosqlite://")
        try:
            async with db.begin() as conn:
                await conn.run_sync(
                    SQLModel.metadata.create_all,
                    tables=[
                        User.__table__,
                        UserSession.__table__,
                        ApiKey.__table__,
                        StaffActionLog.__table__,
                    ],
                )
                # Key issuance only reads IDs and deletion status from these catalogs.
                for table in ("knowledge_bases", "chat_engines"):
                    await conn.execute(
                        text(
                            f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, deleted_at DATETIME)"
                        )
                    )
                await conn.execute(text("INSERT INTO knowledge_bases(id) VALUES (7)"))
            password = "local-test-password"
            hashed = PasswordHelper().hash(password)
            async with AsyncSession(db) as session:
                for name, admin in [("owner", True), ("peer", True), ("member", False)]:
                    session.add(
                        User(
                            email=f"{name}@example.org",
                            hashed_password=hashed,
                            is_verified=True,
                            is_superuser=admin,
                        )
                    )
                await session.commit()

            async def session_dep():
                async with AsyncSession(db, expire_on_commit=False) as session:
                    yield session

            app = FastAPI()
            app.add_middleware(AuditMiddleware)
            app.include_router(
                fastapi_users.get_auth_router(auth_backend), prefix="/auth"
            )
            app.include_router(api_key.router)
            app.include_router(user.router)
            app.dependency_overrides[get_db_async_session] = session_dep
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="https://test.local"
            ) as client:

                async def login(name):
                    client.cookies.clear()
                    response = await client.post(
                        "/auth/login",
                        data={
                            "username": f"{name}@example.org",
                            "password": password,
                        },
                    )
                    assert response.is_success

                await login("owner")
                issued = await client.post(
                    "/api-keys/scoped",
                    json={
                        "description": "test integration",
                        "scopes": ["retrieve:chunks"],
                        "knowledge_base_ids": [7],
                    },
                    headers={"X-Request-ID": "incoming-fixture"},
                )
                assert issued.status_code == 200
                assert issued.headers["cache-control"] == "private, no-store"
                bearer = {"Authorization": "Bearer " + issued.json()["api_key"]}
                listing = await client.get("/api-keys")
                assert listing.headers["cache-control"] == "private, no-store"
                (key,) = listing.json()["items"]
                assert key["description"] == "test integration"
                assert key["scopes"] == ["retrieve:chunks"]
                assert key["knowledge_base_ids"] == [7]
                assert key["expires_at"]
                assert "hashed_secret" not in key
                item = f"/api-keys/{key['id']}"

                client.cookies.clear()
                assert (
                    await client.get("/users/me", headers=bearer)
                ).status_code == 403
                for method, path, body in [
                    ("GET", "/api-keys", None),
                    ("POST", "/api-keys", {"description": "another integration"}),
                    ("DELETE", item, None),
                ]:
                    response = await client.request(
                        method, path, json=body, headers=bearer
                    )
                    assert response.status_code == 401
                await login("member")
                assert (await client.get("/api-keys")).status_code == 403
                await login("peer")
                assert (await client.get("/api-keys")).json()["items"] == []
                assert (await client.delete(item)).is_success
                await login("owner")
                assert (await client.get("/api-keys")).json()["total"] == 1
                removed = await client.delete(
                    item, headers={"X-Request-ID": "incoming-fixture"}
                )
                assert removed.is_success
                assert (await client.delete(item)).is_success
                issue_id = str(UUID(issued.headers["X-Request-ID"]))
                revoke_id = str(UUID(removed.headers["X-Request-ID"]))
                assert issue_id != revoke_id

                async with AsyncSession(db) as history:
                    events = (
                        await history.exec(
                            select(StaffActionLog)
                            .where(
                                StaffActionLog.action.in_(
                                    ["issue_api_key", "revoke_api_key"]
                                )
                            )
                            .order_by(StaffActionLog.id)
                        )
                    ).all()
                    owner = key["user_id"]
                    assert [
                        (e.actor_type, e.actor_id, e.request_id) for e in events
                    ] == [("user", owner, issue_id), ("user", owner, revoke_id)]
                    assert [
                        (e.action, e.target_type, e.target_id, e.before, e.after)
                        for e in events
                    ] == [
                        (
                            "issue_api_key",
                            "api_keys",
                            key["id"],
                            {},
                            {
                                "owner_id": owner,
                                "actor_id": owner,
                                "source": "admin_session",
                                "request_id": issue_id,
                                "account_credential_version": 0,
                                "permission_mode": "scoped",
                                "scopes": ["retrieve:chunks"],
                                "knowledge_base_ids": [7],
                                "chat_engine_ids": [],
                                "expires_at": datetime.fromisoformat(key["expires_at"])
                                .replace(tzinfo=UTC)
                                .isoformat(),
                            },
                        ),
                        (
                            "revoke_api_key",
                            "api_keys",
                            key["id"],
                            {},
                            {
                                "owner_id": owner,
                                "actor_id": owner,
                                "source": "admin_session",
                                "request_id": revoke_id,
                            },
                        ),
                    ]
                client.cookies.clear()
                assert (
                    await client.get("/users/me", headers=bearer)
                ).status_code == 401
        finally:
            await db.dispose()

    asyncio.run(run())
