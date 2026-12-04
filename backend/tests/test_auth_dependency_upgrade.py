import secrets

import bcrypt
import pytest
from argon2 import PasswordHasher
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from sqlmodel import Session, create_engine, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.api.routes import user
from app.auth.users import auth_backend, fastapi_users
from app.core.config import settings
from app.core.db import get_db_async_session
from app.models import User, UserSession


@pytest.mark.parametrize("password_format", ["argon2", "bcrypt"])
def test_existing_account_and_database_sessions(tmp_path, password_format):
    password = secrets.token_urlsafe(24)
    email = "test-user@example.org"
    if password_format == "bcrypt":
        digest = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    else:
        digest = PasswordHasher().hash(password)

    file = tmp_path / "account.db"
    engine = create_engine(f"sqlite:///{file}")
    User.__table__.create(engine)
    UserSession.__table__.create(engine)
    previous_session = secrets.token_urlsafe(32)
    with Session(engine) as db:
        account = User(email=email, hashed_password=digest, is_verified=True)
        db.add(account)
        db.commit()
        db.refresh(account)
        db.add(UserSession(token=previous_session, user_id=account.id))
        db.commit()

    async_engine = create_async_engine(
        f"sqlite+aiosqlite:///{file}", poolclass=NullPool
    )

    async def database():
        async with AsyncSession(async_engine) as session:
            yield session

    app = FastAPI()
    app.dependency_overrides[get_db_async_session] = database
    app.include_router(fastapi_users.get_auth_router(auth_backend), prefix="/auth")
    app.include_router(user.router)
    with TestClient(app, base_url="https://testserver") as client:
        client.cookies.set(
            settings.SESSION_COOKIE_NAME, previous_session, domain="testserver.local"
        )
        assert client.get("/users/me").json()["email"] == email
        assert client.post("/auth/logout").status_code == 204
        assert client.get("/users/me").status_code == 401

        fields = {"username": email, "password": password}
        if password_format == "bcrypt":
            response = client.post(
                "/auth/login",
                files={key: (None, value) for key, value in fields.items()},
            )
        else:
            response = client.post("/auth/login", data=fields)
        assert response.status_code == 204
        assert settings.SESSION_COOKIE_NAME in response.cookies
        assert client.get("/users/me").json()["email"] == email
        assert client.post("/auth/logout").status_code == 204

    with Session(engine) as db:
        assert db.exec(select(UserSession)).all() == []
    engine.dispose()
