from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlmodel import Session, create_engine, select

from app.api.admin_routes.chat_engine import (
    create_chat_engine,
    delete_chat_engine,
    update_chat_engine,
)
from app.models import ChatEngine, ChatEngineUpdate, StaffActionLog


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    ChatEngine.__table__.create(engine)
    StaffActionLog.__table__.create(engine)
    try:
        with Session(engine) as session:
            yield session
    finally:
        engine.dispose()


def test_staff_engine_history_contains_only_entity_and_actor(db):
    owner, editor = SimpleNamespace(id=uuid4()), SimpleNamespace(id=uuid4())
    engine = create_chat_engine(
        db,
        owner,
        ChatEngine(name="fixture-name", engine_options={"prompt": "fixture-text"}),
    )
    update_chat_engine(db, editor, engine.id, ChatEngineUpdate(is_public=True))
    deleted = delete_chat_engine(db, owner, engine.id)
    assert deleted.deleted_at is not None
    rows = db.exec(
        select(StaffActionLog)
        .where(
            StaffActionLog.target_type == "chat_engines",
            StaffActionLog.target_id == engine.id,
        )
        .order_by(StaffActionLog.id)
    ).all()
    assert [(r.action, r.after) for r in rows] == [
        (
            "create_chat_engine",
            {"actor_id": str(owner.id), "fields": ["engine_options", "name"]},
        ),
        ("update_chat_engine", {"actor_id": str(editor.id), "fields": ["is_public"]}),
        ("delete_chat_engine", {"actor_id": str(owner.id), "fields": ["deleted_at"]}),
    ]
    assert all(row.before == {} for row in rows)


def test_failed_engine_audit_rolls_back_default_change(db):
    actor = SimpleNamespace(id=uuid4())
    previous = create_chat_engine(db, actor, ChatEngine(name="first", is_default=True))
    original_id = previous.id

    def unavailable(mapper, connection, row):
        raise RuntimeError("fixture audit unavailable")

    event.listen(StaffActionLog, "before_insert", unavailable)
    try:
        with pytest.raises(RuntimeError, match="fixture audit"):
            create_chat_engine(db, actor, ChatEngine(name="second", is_default=True))
    finally:
        db.rollback()
        event.remove(StaffActionLog, "before_insert", unavailable)
    assert db.get(ChatEngine, original_id).is_default
    assert db.exec(select(ChatEngine.id).where(ChatEngine.name == "second")).all() == []


def test_staff_operation_keeps_request_and_credential_attribution(db):
    from app.security.audit import AuditContext, audit_context, install_audit_hooks

    operator = SimpleNamespace(id=uuid4())
    context = AuditContext(
        actor_id=str(operator.id),
        actor_type="api_key",
        api_key_id=18,
        method="POST",
        privileged=True,
    )
    install_audit_hooks()
    token = audit_context.set(context)
    try:
        engine = create_chat_engine(db, operator, ChatEngine(name="audit-fixture"))
    finally:
        audit_context.reset(token)
    record = db.exec(
        select(StaffActionLog).where(
            StaffActionLog.target_id == engine.id,
            StaffActionLog.action == "create_chat_engine",
        )
    ).one()
    assert (record.actor_id, record.request_id) == (
        str(operator.id),
        context.request_id,
    )
    assert (record.actor_type, record.api_key_id) == ("api_key", 18)
    assert record.changed_fields == ["name"]
