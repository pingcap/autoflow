from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine

from app.api.admin_routes.knowledge_base.document import routes
from app.api.deps import current_superuser, get_db_session
from app.models.chunk import get_kb_chunk_model
from app.models.index_result import IndexFailure


@pytest.fixture
def chunk_client(monkeypatch):
    db = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    kb = SimpleNamespace(id=289, embedding_model=SimpleNamespace(vector_dimension=3))
    monkeypatch.setattr(routes.knowledge_base_repo, "must_get", lambda *_: kb)
    model = get_kb_chunk_model(kb)
    with db.begin() as conn:
        conn.exec_driver_sql("""
            CREATE TABLE documents (id integer PRIMARY KEY, knowledge_base_id integer, data_source_id integer,
                index_status varchar(32), index_result text, updated_at datetime, created_at datetime,
                name varchar(256), hash varchar(32), content text, mime_type varchar(128),
                source_uri varchar(512), meta json, last_modified_at datetime)
        """)
        for doc_id, kb_id in [(1, kb.id), (2, kb.id), (3, kb.id + 1)]:
            conn.exec_driver_sql(
                "INSERT INTO documents (id, knowledge_base_id, name) VALUES (?, ?, ?)",
                (doc_id, kb_id, "Fixture"),
            )
        model.__table__.create(conn)
    with Session(db) as session:
        session.add_all(
            [
                model(
                    id=UUID(int=n),
                    document_id=1 if n <= 42 else 2,
                    hash=str(n),
                    text="Chunk",
                    embedding=[1, 0, 0],
                    meta={},
                    relations={},
                    index_result="old diagnostic",
                )
                for n in range(43, 0, -1)
            ]
        )
        session.commit()

    statements = []

    @event.listens_for(db, "before_cursor_execute")
    def record_sql(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement.lower())

    def read_session():
        with Session(db) as session:
            yield session

    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_db_session] = read_session
    app.dependency_overrides[current_superuser] = lambda: SimpleNamespace(
        is_superuser=True
    )
    try:
        with TestClient(app) as client:
            yield client, f"/admin/knowledge_bases/{kb.id}/documents", statements
    finally:
        db.dispose()


def test_summary_pages_are_ordered_bounded_and_omit_vectors_and_document_content(
    chunk_client,
):
    client, base, statements = chunk_client
    url = f"{base}/1/chunks/page"
    page = client.get(url).raise_for_status().json()
    assert page["document_name"] == "Fixture"
    ids = []
    for expected_length in (20, 20, 2):
        assert len(page["items"]) == expected_length
        for item in page["items"]:
            assert "embedding" not in item
            assert item["index_result"] == IndexFailure.UNKNOWN.value
            ids.append(UUID(item["id"]).int)
        if page["next_cursor"]:
            page = (
                client.get(url, params={"after": page["next_cursor"]})
                .raise_for_status()
                .json()
            )
    assert page["next_cursor"] is None
    assert ids == list(range(1, 43))
    queries = [sql for sql in statements if "from chunks_289" in sql]
    assert len(queries) == 3
    assert all(
        "limit" in sql and "embedding" not in sql and "join" not in sql
        for sql in queries
    )
    assert not any("documents.content" in sql for sql in statements)


def test_legacy_array_and_individual_vector_are_bounded_and_scoped(chunk_client):
    client, base, _ = chunk_client
    url = f"{base}/1/chunks"
    page = client.get(url).raise_for_status().json()
    assert len(page) == 20
    assert page[0]["embedding"] == [1, 0, 0]
    last = (
        client.get(url, params={"after": str(UUID(int=40))}).raise_for_status().json()
    )
    assert [UUID(item["id"]).int for item in last] == [41, 42]
    params = {"chunk_id": str(UUID(int=42)), "limit": 1}
    assert len(client.get(url, params=params).raise_for_status().json()) == 1
    assert client.get(f"{base}/2/chunks", params=params).raise_for_status().json() == []
    assert client.get(f"{base}/3/chunks/page").status_code == 404
    assert client.get(f"{base}/3/chunks").status_code == 404
    for route in (url, f"{url}/page"):
        for invalid in ({"limit": 0}, {"limit": 21}, {"after": "invalid"}):
            assert client.get(route, params=invalid).status_code == 422


def test_both_chunk_routes_require_an_authenticated_administrator(chunk_client):
    client, base, statements = chunk_client
    del client.app.dependency_overrides[current_superuser]
    for suffix in ("chunks", "chunks/page"):
        assert client.get(f"{base}/1/{suffix}").status_code == 401
    assert not any("from chunks_289" in sql for sql in statements)
