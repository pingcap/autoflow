from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from llama_index.core.embeddings import MockEmbedding
from sqlalchemy import event
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from app.models import KnowledgeBase, StaffActionLog, User
from app.models.chunk import get_dynamic_chunk_model
from app.models.entity import get_dynamic_entity_model
from app.models.relationship import get_dynamic_relationship_model
from app.rag.indices.knowledge_graph.graph_store import TiDBGraphEditor, TiDBGraphStore
from app.rag.indices.knowledge_graph.schema import Relationship


@pytest.fixture
def graph():
    database = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    entity = get_dynamic_entity_model(3, "synopsis_audit")
    edge = get_dynamic_relationship_model(3, "synopsis_audit", entity)
    for model in (entity, edge, StaffActionLog):
        model.__table__.create(database)
    editor = TiDBGraphEditor(17, entity, edge, MockEmbedding(embed_dim=3))
    with Session(database) as session:
        related = entity(
            name="Source",
            description="Original",
            description_vec=[0.0] * 3,
            meta={},
            meta_vec=[0.0] * 3,
        )
        session.add(related)
        session.commit()
        related_id = related.id
    try:
        yield database, editor, entity, edge, related_id
    finally:
        database.dispose()


def create_synopsis(editor, session, related_id, actor_id=None):
    return editor.create_synopsis_entity(
        session,
        "Summary",
        "Private description",
        "Private topic",
        {"note": "Private note"},
        [related_id],
        actor_id=actor_id,
    )


def test_synopsis_commits_entity_edge_and_scoped_audit(graph):
    database, editor, entity, edge, related_id = graph
    actor_id = uuid4()
    with Session(database) as session:
        created_id = create_synopsis(editor, session, related_id, actor_id).id
    with Session(database) as session:
        assert session.get(entity, created_id).synopsis_info["entities"] == [related_id]
        link = session.exec(select(edge)).one()
        assert (link.source_entity_id, link.target_entity_id) == (
            created_id,
            related_id,
        )
        assert link.meta == {"relationship_type": "synopsis"}
        log = session.exec(select(StaffActionLog)).one()
        assert (log.action, log.target_type, log.target_id) == (
            "create_synopsis_entity",
            "entity",
            created_id,
        )
        assert log.knowledge_base_id == 17
        assert "name" in log.changed_fields
        assert log.before == {} and log.after == {}
        assert (log.actor_type, log.actor_id) == ("user", str(actor_id))


def test_audit_failure_rolls_back_entity_and_edge(graph):
    database, editor, entity, edge, related_id = graph

    def fail_audit(mapper, connection, record):
        raise RuntimeError("audit storage unavailable")

    event.listen(StaffActionLog, "before_insert", fail_audit)
    try:
        with (
            Session(database) as session,
            pytest.raises(RuntimeError, match="audit storage unavailable"),
        ):
            create_synopsis(editor, session, related_id)
    finally:
        event.remove(StaffActionLog, "before_insert", fail_audit)
    with Session(database) as session:
        assert session.exec(select(entity.id)).all() == [related_id]
        assert session.exec(select(edge)).all() == []
        assert session.exec(select(StaffActionLog)).all() == []


def test_graph_store_relationship_preserves_metadata_and_commit_choice(graph):
    database, editor, entity, edge, related_id = graph
    with Session(database) as session:
        synopsis_id = create_synopsis(editor, session, related_id).id
        source = session.get(entity, synopsis_id)
        target = session.get(entity, related_id)
        store = TiDBGraphStore(
            knowledge_base=KnowledgeBase(id=17, name="Local fixture"),
            dspy_lm=None,
            session=session,
            entity_db_model=entity,
            relationship_db_model=edge,
            chunk_db_model=get_dynamic_chunk_model(3, "synopsis_audit"),
            embed_model=MockEmbedding(embed_dim=3),
        )
        relation = Relationship(
            source_entity=source.name,
            target_entity=target.name,
            relationship_desc="Linked",
        )
        store.create_relationship(
            source, target, relation, {"document_id": 12}, commit=False
        )
        session.rollback()
        assert session.exec(select(edge).where(edge.document_id == 12)).first() is None
        store.create_relationship(source, target, relation, {"document_id": 12})
    with Session(database) as session:
        link = session.exec(select(edge).where(edge.document_id == 12)).one()
        assert (link.source_entity_id, link.target_entity_id) == (
            synopsis_id,
            related_id,
        )
        assert link.description == "Linked" and link.meta == {"document_id": 12}


@pytest.mark.parametrize("target_type", ["entity", "relationship"])
@pytest.mark.parametrize("audit_available", [True, False])
def test_update_and_audit_share_one_transaction(graph, target_type, audit_available):
    database, editor, entity, edge, related_id = graph
    actor_id = uuid4()
    chunk_id = uuid4()
    with Session(database) as session:
        create_synopsis(editor, session, related_id)
        link = session.exec(select(edge)).one()
        link.chunk_id = chunk_id
        session.add(link)
        session.commit()
        link_id = link.id

    model, record_id, update = (
        (entity, related_id, editor.update_entity)
        if target_type == "entity"
        else (edge, link_id, editor.update_relationship)
    )

    def reject_audit(mapper, connection, record):
        raise RuntimeError("audit unavailable")

    with Session(database) as session:
        record = session.get(model, record_id)
        original = record.description
        if audit_available:
            assert (
                update(
                    session, record, {"description": "Revised"}, actor_id=actor_id
                ).id
                == record_id
            )
        else:
            event.listen(StaffActionLog, "before_insert", reject_audit)
            try:
                with pytest.raises(RuntimeError, match="audit unavailable"):
                    update(
                        session, record, {"description": "Revised"}, actor_id=actor_id
                    )
            finally:
                event.remove(StaffActionLog, "before_insert", reject_audit)

    with Session(database) as session:
        record = session.get(model, record_id)
        assert record.description == ("Revised" if audit_available else original)
        assert session.get(edge, link_id).chunk_id == chunk_id
        logs = session.exec(
            select(StaffActionLog).where(StaffActionLog.action == "update")
        ).all()
        if audit_available:
            assert len(logs) == 1
            assert (logs[0].target_type, logs[0].target_id) == (target_type, record_id)
            assert logs[0].before == {}
            assert logs[0].after == {}
            assert logs[0].knowledge_base_id == 17
            assert logs[0].changed_fields == ["description"]
            assert (logs[0].actor_type, logs[0].actor_id) == ("user", str(actor_id))
        else:
            assert logs == []


def test_graph_http_edits_record_the_authenticated_operator(graph, monkeypatch):
    from app.api.admin_routes.knowledge_base.graph import routes
    from app.auth.users import current_superuser
    from app.core.db import get_db_session

    database, editor, _, edge, related_id = graph
    app = FastAPI()
    app.include_router(routes.router)
    kb = KnowledgeBase(id=17, name="Test graph")
    monkeypatch.setattr(routes.knowledge_base_repo, "must_get", lambda *_: kb)
    monkeypatch.setattr(routes, "get_kb_tidb_graph_editor", lambda *_: editor)

    def session():
        with Session(database) as db:
            yield db

    creator, reviser = User(id=uuid4()), User(id=uuid4())
    app.dependency_overrides[get_db_session] = session
    app.dependency_overrides[current_superuser] = lambda: creator
    root = "/admin/knowledge_bases/17/graph"
    with TestClient(app) as client:
        created = client.post(
            root + "/entities/synopsis",
            json={
                "name": "Summary",
                "description": "Private text",
                "topic": "Topic",
                "meta": {},
                "entities": [related_id],
            },
        )
        assert created.is_success
        with Session(database) as db:
            relationship_id = db.exec(select(edge.id)).one()
        app.dependency_overrides[current_superuser] = lambda: reviser
        for target in (f"entities/{related_id}", f"relationships/{relationship_id}"):
            assert client.put(
                f"{root}/{target}", json={"description": "Revised text"}
            ).is_success

    with Session(database) as db:
        events = db.exec(select(StaffActionLog).order_by(StaffActionLog.id)).all()
        assert [(e.action, e.target_type, e.actor_id) for e in events] == [
            ("create_synopsis_entity", "entity", str(creator.id)),
            ("update", "entity", str(reviser.id)),
            ("update", "relationship", str(reviser.id)),
        ]
