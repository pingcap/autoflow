from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlmodel import Session, create_engine

from app.api.admin_routes.knowledge_base.document import routes
from app.exceptions import DocumentNotFound
from app.models import Document
from app.models.document import DocIndexTaskStatus
from app.repositories import document_repo
from app.tasks import build_index


@pytest.fixture
def scope(monkeypatch):
    db = create_engine("sqlite://")
    with db.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE documents (id integer PRIMARY KEY, knowledge_base_id integer)"
        )
        conn.exec_driver_sql("INSERT INTO documents VALUES (11, 1), (12, 2), (13, 1)")
    items = {
        11: SimpleNamespace(id=11, index_status=DocIndexTaskStatus.FAILED),
        12: SimpleNamespace(id=12, index_status=DocIndexTaskStatus.FAILED),
        13: SimpleNamespace(id=13, index_status=DocIndexTaskStatus.COMPLETED),
    }

    class Documents:
        def exec(self, stmt):
            # Run the production ownership predicate on sample rows, projecting
            # only the ID so the fixture doesn't require vector or graph tables.
            with Session(db) as session:
                ids = (
                    session.execute(stmt.with_only_columns(Document.id)).scalars().all()
                )
            return SimpleNamespace(all=lambda: [items[i] for i in ids])

        add = Mock()
        commit = Mock()

    monkeypatch.setattr(
        routes.knowledge_base_repo,
        "must_get",
        lambda _, kb_id: SimpleNamespace(id=kb_id),
    )
    yield Documents()
    db.dispose()


def test_batch_validates_all_members_before_processing(scope, monkeypatch):
    queued = Mock()
    monkeypatch.setattr(routes.build_index_for_document, "delay", queued)
    with pytest.raises(DocumentNotFound):
        routes.rebuild_kb_document_index_by_ids(scope, 1, [11, 12])
    scope.add.assert_not_called()
    scope.commit.assert_not_called()
    queued.assert_not_called()


def test_active_documents_and_duplicates_have_consistent_results(scope, monkeypatch):
    monkeypatch.setattr(routes, "get_kb_chunk_model", lambda _: object)
    fetch = Mock(return_value=[])
    monkeypatch.setattr(routes.ChunkRepo, "fetch_by_document_ids", fetch)
    queued = Mock()
    monkeypatch.setattr(routes.build_index_for_document, "delay", queued)
    result = routes.rebuild_kb_document_index_by_ids(scope, 1, [11, 11, 13])
    assert result.reindex_document_ids == [11]
    assert result.ignore_document_ids == [13]
    queued.assert_called_once_with(1, 11)
    fetch.assert_called_once_with(scope, [13])
    scope.commit.assert_called_once()


@pytest.mark.parametrize(
    "route, param",
    [
        (routes.get_kb_document_by_id, "doc_id"),
        (routes.list_kb_document_chunks, "doc_id"),
        (routes.remove_kb_document, "document_id"),
    ],
)
def test_document_routes_validate_knowledge_base_membership(scope, route, param):
    with pytest.raises(DocumentNotFound):
        route(session=scope, user=None, kb_id=1, **{param: 12})
    scope.commit.assert_not_called()


def test_repository_accepts_empty_and_scoped_lookups(scope):
    assert document_repo.require_in_knowledge_base(scope, 2, []) == []
    assert [
        doc.id for doc in document_repo.require_in_knowledge_base(scope, 2, [12])
    ] == [12]


def test_worker_rechecks_membership_before_indexing(monkeypatch):
    db = Mock()
    db.get.return_value = SimpleNamespace(
        knowledge_base_id=2, index_status=DocIndexTaskStatus.PENDING
    )
    monkeypatch.setattr(
        build_index, "Session", lambda *_args, **_kwargs: nullcontext(db)
    )
    monkeypatch.setattr(
        build_index.knowledge_base_repo,
        "must_get",
        lambda _session, kb_id: SimpleNamespace(id=kb_id),
    )
    setup = Mock()
    monkeypatch.setattr(build_index, "get_kb_llm", setup)
    build_index.build_index_for_document.run(1, 12)
    setup.assert_not_called()
    db.commit.assert_not_called()
