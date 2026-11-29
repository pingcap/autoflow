import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlmodel import Session, create_engine

from app.exceptions import KBIsUsedByChatEngines, KBNotFound
from app.models.chat_engine import KnowledgeBaseOption
from app.repositories import chat_engine_repo, knowledge_base_repo
from app.tasks import knowledge_base as kb_tasks


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE knowledge_bases (id INTEGER PRIMARY KEY, deleted_at DATETIME)"
        )
        conn.exec_driver_sql(
            "INSERT INTO knowledge_bases VALUES (1,NULL),(2,NULL),(3,CURRENT_TIMESTAMP)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE chat_engines (id INTEGER PRIMARY KEY,name TEXT,is_default BOOL,deleted_at DATETIME,engine_options JSON)"
        )
        configs = [
            {"linked_knowledge_base": {"id": "1"}},
            {"linked_knowledge_bases": [{"id": "01"}, {"id": 2}]},
            {"linked_knowledge_base": {"id": 1}, "linked_knowledge_bases": [{"id": 2}]},
            {"linked_knowledge_bases": []},
        ]
        for ident, config in enumerate(configs, 1):
            conn.exec_driver_sql(
                "INSERT INTO chat_engines VALUES (?, ?, 0, NULL, ?)",
                (ident, f"fixture-{ident}", json.dumps({"knowledge_base": config})),
            )
        conn.exec_driver_sql(
            "UPDATE chat_engines SET deleted_at=CURRENT_TIMESTAMP WHERE id=1"
        )
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_link_listing_matches_runtime_resolution_for_both_config_shapes(db):
    assert [e.id for e in knowledge_base_repo.list_linked_chat_engines(db, 1)] == [2]
    assert {e.id for e in knowledge_base_repo.list_linked_chat_engines(db, 2)} == {2, 3}
    assert KnowledgeBaseOption.model_validate(
        {"linked_knowledge_base": {"id": 1}, "linked_knowledge_bases": None}
    ).ids() == [1]
    assert KnowledgeBaseOption().ids() == []


def test_delete_rechecks_current_links_and_rejects_before_marking_deleted(db):
    kb = SimpleNamespace(id=1, deleted_at=None)
    with pytest.raises(KBIsUsedByChatEngines) as err:
        knowledge_base_repo.delete(db, kb)
    assert err.value.status_code == 409
    assert kb.deleted_at is None


def test_writers_reject_inactive_or_missing_knowledge_bases(db):
    chat_engine_repo.lock_linked_knowledge_bases(
        db, {"knowledge_base": {"linked_knowledge_bases": [{"id": 2}, {"id": 1}]}}
    )
    for kb_id in [3, 4]:
        with pytest.raises(KBNotFound):
            chat_engine_repo.lock_linked_knowledge_bases(
                db, {"knowledge_base": {"linked_knowledge_base": {"id": kb_id}}}
            )


@pytest.mark.parametrize("deleted,linked", [(None, False), ("soft deleted", True)])
def test_purge_rechecks_before_touching_data(monkeypatch, deleted, linked):
    session = Mock()
    monkeypatch.setattr(kb_tasks, "Session", lambda _: nullcontext(session))
    monkeypatch.setattr(
        knowledge_base_repo,
        "must_get",
        lambda *_a, **_kw: SimpleNamespace(deleted_at=deleted),
    )
    monkeypatch.setattr(
        knowledge_base_repo,
        "list_linked_chat_engines",
        lambda *_: [1] if linked else [],
    )
    graph = Mock()
    monkeypatch.setattr(kb_tasks, "get_kb_tidb_graph_store", graph)
    kb_tasks.purge_knowledge_base_related_resources.run(1)
    graph.assert_not_called()
    session.commit.assert_not_called()
