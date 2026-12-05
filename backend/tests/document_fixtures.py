import json
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine

from app.api.routes import document
from app.auth.users import optional_current_user
from app.core.config import settings
from app.core.db import get_db_session


@pytest.fixture()
def download(tmp_path, monkeypatch):
    chat_id, owner_id = uuid4(), uuid4()
    name = "uploads/fixture/guide.txt"
    file = tmp_path / name
    file.parent.mkdir(parents=True)
    file.write_bytes(b"Guide\n")
    monkeypatch.setattr(settings, "LOCAL_FILE_STORAGE_PATH", str(tmp_path))
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def json_support(conn, _):
        def contains(array, item):
            required = json.loads(item).items()
            return any(required <= source.items() for source in json.loads(array))

        conn.create_function("json_contains", 2, contains)

    with engine.begin() as conn:
        for statement in [
            "CREATE TABLE documents (id integer, source_uri text, data_source_id integer)",
            "CREATE TABLE data_sources (id integer, user_id text, data_source_type text, deleted_at text)",
            "CREATE TABLE uploads (path text, name text, mime_type text, user_id text)",
            "CREATE TABLE chats (id text, user_id text, engine_id integer, visibility integer, deleted_at text, engine_options json, browser_id text)",
            "CREATE TABLE chat_engines (id integer, is_public integer, deleted_at text, engine_options json)",
            "CREATE TABLE chat_messages (id integer, role text, chat_id text, sources json)",
        ]:
            conn.exec_driver_sql(statement)
        conn.exec_driver_sql("INSERT INTO documents VALUES (1, ?, 7)", (name,))
        conn.exec_driver_sql(
            "INSERT INTO data_sources VALUES (7, ?, 'file', NULL)", (owner_id.hex,)
        )
        conn.exec_driver_sql(
            "INSERT INTO uploads VALUES (?, 'Guide.txt', 'text/plain', ?)",
            (name, owner_id.hex),
        )
        conn.exec_driver_sql(
            "INSERT INTO chats VALUES (?, ?, 1, 1, NULL, '{}', NULL)",
            (chat_id.hex, owner_id.hex),
        )
        conn.exec_driver_sql("INSERT INTO chat_engines VALUES (1, 1, NULL, '{}')")
        conn.exec_driver_sql(
            "INSERT INTO chat_messages VALUES (1, 'assistant', ?, ?)",
            (
                chat_id.hex,
                json.dumps([{"id": 1, "name": "Guide.txt", "source_uri": name}]),
            ),
        )
    app = FastAPI()
    from app.auth.browser_session import identify_browser

    app.middleware("http")(identify_browser)
    app.include_router(document.router)

    def session():
        with Session(engine) as db:
            yield db

    app.dependency_overrides[get_db_session] = session
    app.dependency_overrides[optional_current_user] = lambda: None
    with TestClient(app) as client:
        yield client, app, engine, chat_id, owner_id
    engine.dispose()
