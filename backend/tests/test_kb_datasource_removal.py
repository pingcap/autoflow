from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import registry
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from app.api.admin_routes.knowledge_base.data_source.routes import router
from app.api.deps import current_superuser, get_db_session
from app.exceptions import KBDataSourceNotFound, KBNotFound
from app.models import DataSource, KnowledgeBaseDataSource, User
from app.models.knowledge_base import PendingDataSourceRemoval
from app.repositories import knowledge_base_repo
from app.tasks import knowledge_base as tasks


@pytest.fixture
def fixture(monkeypatch):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    models = registry()
    metadata = models.metadata

    def table(name, *columns):
        cls = type(name, (), {})
        models.map_imperatively(
            cls,
            sa.Table(
                name, metadata, sa.Column("id", sa.Integer, primary_key=True), *columns
            ),
        )
        return cls

    kb = table("knowledge_bases", sa.Column("deleted_at", sa.DateTime))
    docs = table(
        "documents",
        sa.Column("knowledge_base_id", sa.Integer),
        sa.Column("data_source_id", sa.Integer),
    )
    chunk = table("chunks_fixture", sa.Column("document_id", sa.Integer))
    entity = table("entities_fixture")
    edge = table(
        "edges_fixture",
        sa.Column("chunk_id", sa.Integer),
        sa.Column("source_entity_id", sa.Integer),
        sa.Column("target_entity_id", sa.Integer),
    )
    metadata.create_all(engine)
    for model in (User, DataSource, KnowledgeBaseDataSource, PendingDataSourceRemoval):
        model.__table__.create(engine)
    with Session(engine) as db:
        db.add_all([kb(id=1), kb(id=2)])
        for ident in (7, 8, 9):
            db.add(
                DataSource(
                    id=ident,
                    name="fixture",
                    description="",
                    data_source_type="file",
                    config=[],
                )
            )
        db.flush()
        for k, d in ((1, 7), (2, 7), (1, 8), (2, 9)):
            db.add(KnowledgeBaseDataSource(knowledge_base_id=k, data_source_id=d))
        for ident, k, d in ((11, 1, 7), (12, 2, 7), (13, 1, 8), (14, 2, 9)):
            db.add(docs(id=ident, knowledge_base_id=k, data_source_id=d))
            db.add(chunk(id=ident, document_id=ident))
            db.add(entity(id=ident))
            db.add(
                edge(
                    id=ident,
                    chunk_id=ident,
                    source_entity_id=ident,
                    target_entity_id=ident,
                )
            )
        db.commit()
    monkeypatch.setattr(tasks, "engine", engine)

    def get_kb(session, ident, **_):
        result = session.get(kb, ident)
        if result is None:
            raise KBNotFound(ident)
        return result

    monkeypatch.setattr(knowledge_base_repo, "must_get", get_kb)
    monkeypatch.setattr(knowledge_base_repo, "list_linked_chat_engines", lambda *_: [])
    monkeypatch.setattr(tasks, "get_kb_chunk_model", lambda _: chunk)
    monkeypatch.setattr(tasks, "get_kb_entity_model", lambda _: entity)
    monkeypatch.setattr(tasks, "get_kb_relationship_model", lambda _: edge)
    monkeypatch.setattr(tasks.stats_for_knowledge_base, "delay", Mock())
    yield SimpleNamespace(
        engine=engine, kb=kb, docs=docs, chunk=chunk, entity=entity, edge=edge
    )
    models.dispose()
    engine.dispose()


def detach(db, kb_id, source):
    knowledge_base_repo.remove_kb_datasource(db, kb_id, source)
    db.commit()


def test_membership_and_idempotent_shared_source_removal(fixture):
    with Session(fixture.engine) as db:
        owner = db.get(fixture.kb, 1)
        assert knowledge_base_repo.must_get_kb_datasource(db, owner, 7).id == 7
        with pytest.raises(KBDataSourceNotFound):
            knowledge_base_repo.must_get_kb_datasource(db, owner, 9)
        detach(db, 1, 7)
        detach(db, 1, 7)
        assert db.get(PendingDataSourceRemoval, (1, 7)) is not None
        assert knowledge_base_repo.get_kb_datasource(db, owner, 7) is None
        assert (
            knowledge_base_repo.must_get_kb_datasource(db, db.get(fixture.kb, 2), 7).id
            == 7
        )
    tasks.purge_kb_datasource_related_resources.run(1, 7)
    tasks.purge_kb_datasource_related_resources.run(1, 7)
    with Session(fixture.engine) as db:
        for model in (fixture.docs, fixture.chunk, fixture.edge, fixture.entity):
            assert set(db.exec(select(model.id))) == {12, 13, 14}
        assert db.get(PendingDataSourceRemoval, (1, 7)) is None
        assert db.get(DataSource, 7).deleted_at is None
        detach(db, 2, 7)
    tasks.purge_kb_datasource_related_resources.run(2, 7)
    with Session(fixture.engine) as db:
        assert db.get(DataSource, 7) is None
        assert set(db.exec(select(fixture.docs.id))) == {13, 14}


def test_whole_kb_purge_includes_pending_removals_and_preserves_shared_sources(
    fixture, monkeypatch
):
    store = Mock()
    monkeypatch.setattr(tasks, "get_kb_tidb_graph_store", lambda *_: store)
    monkeypatch.setattr(tasks, "get_kb_tidb_vector_store", lambda *_: store)
    with Session(fixture.engine) as db:
        detach(db, 1, 8)
        db.get(fixture.kb, 1).deleted_at = datetime.now()
        db.commit()
    tasks.purge_knowledge_base_related_resources.run(1)
    tasks.purge_knowledge_base_related_resources.run(1)
    tasks.purge_kb_datasource_related_resources.run(1, 8)
    with Session(fixture.engine) as db:
        assert db.get(fixture.kb, 1) is None
        assert db.get(KnowledgeBaseDataSource, (2, 7)) is not None
        assert set(db.exec(select(DataSource.id))) == {7, 9}
        assert set(db.exec(select(fixture.docs.id))) == {12, 14}
        assert db.get(PendingDataSourceRemoval, (1, 8)) is None


def test_legacy_detached_removal_uses_existing_document_scope(fixture):
    with Session(fixture.engine) as db:
        db.delete(db.get(KnowledgeBaseDataSource, (1, 8)))
        db.get(DataSource, 8).deleted_at = datetime.now()
        db.commit()
    tasks.purge_kb_datasource_related_resources.run(1, 8)
    with Session(fixture.engine) as db:
        assert db.get(DataSource, 8) is None
        assert set(db.exec(select(fixture.docs.id))) == {11, 12, 14}


def test_import_rechecks_membership_after_loading(fixture, monkeypatch):
    def documents():
        with Session(fixture.engine) as db:
            detach(db, 1, 7)
        yield SimpleNamespace(knowledge_base_id=1, data_source_id=7)

    loader = Mock()
    loader.load_documents.side_effect = documents
    monkeypatch.setattr(tasks, "get_data_source_loader", lambda *_: loader)
    enqueue = Mock()
    monkeypatch.setattr(tasks.build_index_for_document, "delay", enqueue)
    tasks.import_documents_from_kb_datasource.run(1, 7)
    loader.load_documents.assert_called_once()
    enqueue.assert_not_called()


def test_retry_http_removal_after_broker_interruption(fixture, monkeypatch):
    app = FastAPI()
    app.include_router(router)

    def session():
        with Session(fixture.engine) as db:
            yield db

    app.dependency_overrides[get_db_session] = session
    app.dependency_overrides[current_superuser] = lambda: object()
    enqueue = Mock(side_effect=[RuntimeError("fixture queue unavailable"), None])
    monkeypatch.setattr(
        tasks.purge_kb_datasource_related_resources, "apply_async", enqueue
    )
    with TestClient(app) as client:
        path = "/admin/knowledge_bases/1/datasources/7"
        assert client.delete(path).status_code == 500
        with Session(fixture.engine) as db:
            assert db.get(PendingDataSourceRemoval, (1, 7)) is not None
            assert db.get(KnowledgeBaseDataSource, (2, 7)) is not None
        assert client.delete(path).status_code == 200
    assert enqueue.call_count == 2
    enqueue.assert_called_with(args=[1, 7], countdown=5)
