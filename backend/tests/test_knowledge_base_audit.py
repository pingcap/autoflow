from uuid import uuid4

import pytest
from sqlalchemy import Text, event
from sqlmodel import Session, create_engine, select

from app.api.admin_routes.knowledge_base import routes
from app.api.admin_routes.knowledge_base.models import (
    KnowledgeBaseCreate,
    KnowledgeBaseUpdate,
)
from app.exceptions import InternalServerError, KBNotFound
from app.models import (
    ChatEngine,
    DataSource,
    EmbeddingModel,
    KnowledgeBase,
    KnowledgeBaseDataSource,
    LLM,
    StaffActionLog,
    User,
)
from app.models.knowledge_base import GeneralChunkingConfig
from app.repositories import knowledge_base_repo


@pytest.fixture
def db(monkeypatch):
    engine = create_engine("sqlite://")
    with monkeypatch.context() as schema:
        schema.setattr(KnowledgeBase.__table__.c.description, "type", Text())
        for model in (
            User,
            LLM,
            EmbeddingModel,
            KnowledgeBase,
            DataSource,
            KnowledgeBaseDataSource,
            ChatEngine,
            StaffActionLog,
        ):
            model.__table__.create(engine)
    try:
        with Session(engine) as session:
            yield session
    finally:
        engine.dispose()


def test_knowledge_base_operations_and_audit_commit_together(db, monkeypatch):
    actors = [
        User(id=uuid4(), email=f"{uuid4()}@example.invalid", hashed_password="fixture")
        for _ in range(2)
    ]
    db.add_all(actors)
    db.commit()
    creator, editor = actors

    # Exercise the normal request functions without provisioning index storage
    # or submitting Celery jobs during a database test.
    for func in ("init_kb_tidb_vector_store", "init_kb_tidb_graph_store"):
        monkeypatch.setattr(routes, func, lambda *_: None)
    monkeypatch.setattr(
        routes.import_documents_for_knowledge_base, "delay", lambda *_: None
    )
    purges = []
    monkeypatch.setattr(
        routes.purge_knowledge_base_related_resources,
        "apply_async",
        lambda **kw: purges.append(kw["args"]),
    )
    monkeypatch.setattr(routes.llm_repo, "must_get_default", lambda _: LLM())
    monkeypatch.setattr(
        routes.embedding_model_repo, "must_get_default", lambda _: EmbeddingModel()
    )

    def create():
        return routes.create_knowledge_base(
            db, creator, KnowledgeBaseCreate(name="private name")
        )

    kb_id = create().id
    change = KnowledgeBaseUpdate(
        description="private description",
        chunking_config=GeneralChunkingConfig(paragraph_separator="private separator"),
    )

    def reject_audit(*_):
        raise RuntimeError("fixture audit unavailable")

    event.listen(StaffActionLog, "before_insert", reject_audit)
    try:
        for operation in (
            create,
            lambda: routes.update_knowledge_base_setting(db, editor, kb_id, change),
            lambda: routes.delete_knowledge_base(db, editor, kb_id),
        ):
            with pytest.raises(InternalServerError):
                operation()
            db.rollback()
    finally:
        event.remove(StaffActionLog, "before_insert", reject_audit)

    active = knowledge_base_repo.must_get(db, kb_id)
    assert active.updated_by == creator.id and active.description is None
    assert active.deleted_by is None and purges == []
    assert (
        len(
            db.exec(
                select(KnowledgeBase.id).where(KnowledgeBase.name == "private name")
            ).all()
        )
        == 1
    )

    routes.update_knowledge_base_setting(db, editor, kb_id, change)
    routes.update_knowledge_base_setting(db, creator, kb_id, change)
    assert active.updated_by == editor.id
    routes.delete_knowledge_base(db, creator, kb_id)
    assert active.deleted_by == creator.id and purges == [[kb_id]]
    with pytest.raises(KBNotFound):
        knowledge_base_repo.update(
            db, active, KnowledgeBaseUpdate(name="late change"), actor_id=editor.id
        )

    history = db.exec(
        select(StaffActionLog)
        .where(
            StaffActionLog.target_type == "knowledge_bases",
            StaffActionLog.target_id == kb_id,
        )
        .order_by(StaffActionLog.id)
    ).all()
    assert [row.actor_id for row in history] == [
        str(creator.id),
        str(editor.id),
        str(creator.id),
    ]
    assert all(
        row.actor_type == "user" and row.knowledge_base_id == kb_id for row in history
    )
    assert [(row.action, row.before, row.after) for row in history] == [
        (
            "create_knowledge_base",
            {},
            {"actor_id": str(creator.id), "active": True, "data_source_count": 0},
        ),
        (
            "update_knowledge_base",
            {"has_description": False, "chunking_mode": "general"},
            {
                "actor_id": str(editor.id),
                "fields": ["chunking_config", "description"],
                "has_description": True,
                "chunking_mode": "general",
            },
        ),
        (
            "delete_knowledge_base",
            {"active": True},
            {"actor_id": str(creator.id), "active": False},
        ),
    ]
