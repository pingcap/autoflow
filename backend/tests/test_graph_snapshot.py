import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from llama_index.core.embeddings import MockEmbedding
from sqlalchemy import event
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine

from app.api.admin_routes.knowledge_base.graph import routes
from app.api.deps import get_db_session
from app.auth.users import current_superuser
from app.models import KnowledgeBase
from app.models.entity import get_dynamic_entity_model
from app.models.relationship import get_dynamic_relationship_model
from app.rag.indices.knowledge_graph.graph_store import tidb_graph_store as graphs


@pytest.fixture
def graph_database():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )

    # Match TiDB's byte counts for Unicode on older SQLite releases.
    @event.listens_for(engine, "connect")
    def byte_length(conn, _):
        conn.create_function(
            "octet_length",
            1,
            lambda value: len(value.encode()) if value is not None else None,
        )

    yield engine
    engine.dispose()


def test_graph_snapshot_and_stream(graph_database, monkeypatch):
    engine = graph_database
    entity = get_dynamic_entity_model(2, "snapshot")
    edge = get_dynamic_relationship_model(2, "snapshot", entity)
    with engine.begin() as conn:
        entity.__table__.create(conn)
        edge.__table__.create(conn)
    with Session(engine) as db:
        for identifier, name in [(3, "手册"), (7, "Notes")]:
            db.add(
                entity(
                    id=identifier,
                    name=name,
                    description="Description",
                    meta={"chapter": 1},
                    description_vec=[0, 1],
                    meta_vec=[1, 0],
                )
            )
        db.commit()
        db.add(
            edge(
                id=9,
                source_entity_id=3,
                target_entity_id=7,
                description="includes",
                meta={"chapter": 2},
                weight=2,
                description_vec=[1, 0],
            )
        )
        db.commit()

    queries = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            queries.append(statement.lower())

    event.listen(engine, "before_cursor_execute", capture)
    kb = KnowledgeBase(id=1, name="Handbook")

    def session():
        with Session(engine) as db:
            yield db

    def store(db, kb):
        return graphs.TiDBGraphStore(
            kb,
            None,
            entity,
            edge,
            None,
            session=db,
            embed_model=MockEmbedding(embed_dim=2),
        )

    monkeypatch.setattr(routes.knowledge_base_repo, "must_get", lambda db, kb_id: kb)
    monkeypatch.setattr(routes, "get_kb_tidb_graph_store", store)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_db_session] = session
    app.dependency_overrides[current_superuser] = lambda: object()
    path = "/admin/knowledge_bases/1/graph/entire_graph"
    with TestClient(app) as client:
        monkeypatch.setattr(graphs, "SNAPSHOT_MAX_ROWS", 3)
        result = client.post(path)
        assert result.status_code == 200, result.text
        snapshot = result.json()
        assert [row["id"] for row in snapshot["entities"]] == [3, 7]
        assert snapshot["entities"][0]["meta"] == {"chapter": 1}
        rel = snapshot["relationships"][0]
        assert (rel["id"], rel["meta"], rel["rag_description"]) == (
            9,
            {"chapter": 2},
            "手册 -> includes -> Notes",
        )
        assert all(
            "_vec" not in query and "synopsis_info" not in query for query in queries
        )

        monkeypatch.setattr(graphs, "SNAPSHOT_MAX_ROWS", 2)
        assert client.post(path).status_code == 413
        monkeypatch.setattr(graphs, "SNAPSHOT_MAX_ROWS", 3)
        monkeypatch.setattr(graphs, "SNAPSHOT_MAX_TEXT_BYTES", 4)
        queries.clear()
        assert client.post(path).status_code == 413
        assert len(queries) == 1 and "octet_length" in queries[0]

        monkeypatch.setattr(routes, "GRAPH_STREAM_PAGE_ROWS", 1)
        queries.clear()
        result = client.get(path + "/stream")
        assert result.status_code == 200
        frames = [
            json.loads(line.removeprefix("data: "))
            for line in result.text.splitlines()
            if line
        ]
        assert [frame["type"] for frame in frames] == [
            "entities",
            "entities",
            "relationships",
            "complete",
        ]
        assert [frame["data"][0]["id"] for frame in frames[:-1]] == [3, 7, 9]
        assert all(
            "_vec" not in query and "synopsis_info" not in query for query in queries
        )
