from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from app.api.routes.chat import router
from app.auth.users import current_user, optional_current_user
from app.core.db import get_db_session
from app.models import (
    Chat,
    ChatEngine,
    ChatMessage,
    ChatVisibility,
    LLM,
    RerankerModel,
    User,
)


def test_owner_can_share_and_unshare_a_saved_chat():
    db = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    tables = [User, LLM, RerankerModel, ChatEngine, Chat, ChatMessage]
    SQLModel.metadata.create_all(db, tables=[model.__table__ for model in tables])
    with Session(db, expire_on_commit=False) as session:
        owner = User(
            email="owner@example.com", hashed_password="fixture", is_verified=True
        )
        other = User(
            email="reader@example.com", hashed_password="fixture", is_verified=True
        )
        engine = ChatEngine(name="fixture", is_public=True)
        session.add_all([owner, other, engine])
        session.commit()
        chat = Chat(
            title="Original",
            engine_id=engine.id,
            user_id=owner.id,
            visibility=ChatVisibility.PUBLIC,
        )
        session.add(chat)
        session.commit()
        path = f"/chats/{chat.id}"

    def db_session():
        with Session(db) as session:
            yield session

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db_session] = db_session
    app.dependency_overrides[optional_current_user] = lambda: None
    app.dependency_overrides[current_user] = lambda: owner

    @app.middleware("http")
    async def browser(request, call_next):
        request.state.browser_id = None
        return await call_next(request)

    with TestClient(app) as client:
        assert client.get(path).status_code == 200
        hidden = client.put(path, json={"visibility": 0})
        assert hidden.status_code == 200
        assert hidden.json()["title"] == "Original"
        assert client.get(path).status_code == 403
        renamed = client.put(path, json={"title": "Updated"})
        assert renamed.status_code == 200
        assert renamed.json()["visibility"] == ChatVisibility.PRIVATE
        for body in ({"visibility": None}, {"title": None}, {"visibility": 2}):
            assert client.put(path, json=body).status_code == 422
        app.dependency_overrides[current_user] = lambda: other
        assert client.put(path, json={"visibility": 1}).status_code == 403
        assert client.get(path).status_code == 403
        app.dependency_overrides[current_user] = lambda: owner
        assert client.put(path, json={"visibility": 1}).status_code == 200
        shared = client.get(path)
        assert shared.status_code == 200
        assert shared.json()["chat"]["title"] == "Updated"
