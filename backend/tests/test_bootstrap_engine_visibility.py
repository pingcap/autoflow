import asyncio
from datetime import datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlmodel import Session, SQLModel, create_engine

from app.auth.session_strategy import session_token_digest
from app.api.routes import index
from app.api.routes.models import OptionalConfigStatus, RequiredConfigStatus
from app.core.config import settings
from app.core.db import get_db_async_session, get_db_session
from app.models import ChatEngine, LLM, RerankerModel, User, UserSession


@pytest.mark.parametrize(
    ("account", "expected"),
    [
        (None, [1]),
        ((True, True, False), [1]),
        ((True, False, True), [1]),
        ((False, True, True), [1]),
        ((True, True, True), [1, 2]),
    ],
)
def test_bootstrap_only_exposes_private_migration_ids_to_verified_admin_sessions(
    tmp_path, monkeypatch, account, expected
):
    filename = tmp_path / "bootstrap.sqlite"
    db = create_engine(
        f"sqlite:///{filename}", connect_args={"check_same_thread": False}
    )
    auth_db = create_async_engine(f"sqlite+aiosqlite:///{filename}")
    try:
        SQLModel.metadata.create_all(
            db,
            tables=[
                m.__table__ for m in (LLM, RerankerModel, ChatEngine, User, UserSession)
            ],
        )
        with Session(db) as session:
            for id_, public, options, deleted in [
                (1, True, {}, None),
                (2, False, {}, None),
                (3, True, {}, datetime(2020, 1, 1)),
                (
                    4,
                    False,
                    {"knowledge_base": {"linked_knowledge_base": {"id": 7}}},
                    None,
                ),
                (5, True, {"knowledge_base": {"linked_knowledge_bases": []}}, None),
            ]:
                session.add(
                    ChatEngine(
                        id=id_,
                        name=f"engine-{id_}",
                        is_public=public,
                        engine_options=options,
                        deleted_at=deleted,
                    )
                )
            if account is not None:
                user = User(
                    email="session@example.com",
                    hashed_password="unused",
                    is_active=account[0],
                    is_verified=account[1],
                    is_superuser=account[2],
                )
                session.add(user)
                session.flush()
                session.add(
                    UserSession(
                        token=session_token_digest("local-session"), user_id=user.id
                    )
                )
            session.commit()
        required = RequiredConfigStatus(
            default_llm=True,
            default_embedding_model=True,
            default_chat_engine=True,
            knowledge_base=True,
        )
        optional = OptionalConfigStatus(langfuse=False, default_reranker=False)
        monkeypatch.setattr(index, "check_rag_required_config", lambda _: required)
        monkeypatch.setattr(index, "check_rag_optional_config", lambda _: optional)

        def session_dep():
            with Session(db) as session:
                yield session

        app = FastAPI()
        app.include_router(index.router)
        app.dependency_overrides[get_db_session] = session_dep

        async def auth_session_dep():
            async with AsyncSession(auth_db) as session:
                yield session

        app.dependency_overrides[get_db_async_session] = auth_session_dep
        with TestClient(app) as client:
            if account is not None:
                client.cookies.set(settings.SESSION_COOKIE_NAME, "local-session")
            response = client.get("/system/bootstrap-status")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "private, no-store"
        data = response.json()
        assert (
            sorted(data["need_migration"]["chat_engines_without_kb_configured"])
            == expected
        )
        assert data["required"] == required.model_dump()
        assert data["optional"] == optional.model_dump()
    finally:
        asyncio.run(auth_db.dispose())
        db.dispose()
