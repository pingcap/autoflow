from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import event
from sqlmodel import Session, create_engine, select

from app.api.admin_routes.embedding_model import routes as embedding
from app.api.admin_routes.embedding_model.models import EmbeddingModelCreate
from app.api.admin_routes.llm import routes as llm
from app.api.admin_routes.reranker_model import routes as reranker
from app.models import EmbeddingModel, LLM, RerankerModel, StaffActionLog
from app.repositories.embedding_model import embedding_model_repo
from app.repositories.llm import llm_repo
from app.repositories.reranker_model import reranker_model_repo


CATALOGS = [
    (LLM, LLM, "openai", llm.create_llm, llm.set_default_llm, llm.delete_llm),
    (
        EmbeddingModel,
        EmbeddingModelCreate,
        "openai",
        embedding.create_embedding_model,
        embedding.set_default_embedding_model,
        embedding.delete_embedding_model,
    ),
    (
        RerankerModel,
        RerankerModel,
        "jina",
        reranker.create_reranker_model,
        reranker.set_default_reranker_model,
        reranker.delete_reranker_model,
    ),
]


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        for model in (LLM, EmbeddingModel, RerankerModel, StaffActionLog):
            model.__table__.create(connection)
        connection.exec_driver_sql(
            "CREATE TABLE chat_engines (id INTEGER PRIMARY KEY, llm_id INTEGER, "
            "fast_llm_id INTEGER, reranker_id INTEGER, updated_at DATETIME)"
        )
        connection.exec_driver_sql(
            "CREATE TABLE knowledge_bases (id INTEGER PRIMARY KEY, llm_id INTEGER, "
            "embedding_model_id INTEGER, updated_at DATETIME)"
        )
    try:
        with Session(engine) as session:
            yield session
    finally:
        engine.dispose()


@pytest.mark.parametrize("model,dto,provider,create,set_default,remove", CATALOGS)
def test_model_lifecycle_records_only_committed_admin_operations(
    db, model, dto, provider, create, set_default, remove
):
    creator, editor = SimpleNamespace(id=uuid4()), SimpleNamespace(id=uuid4())
    supplied = dict(
        name="private display name",
        model="fixture",
        provider=provider,
        credentials="private fixture credential",
        config={"system_prompt": "private prompt"} if model is LLM else {},
    )
    if model is EmbeddingModel:
        supplied["vector_dimension"] = 32
    first = create(db, creator, dto(**supplied, is_default=True))
    current = create(db, creator, dto(**supplied))
    previous_id, current_id = first.id, current.id

    def audit_unavailable(*_):
        raise RuntimeError("fixture audit unavailable")

    event.listen(StaffActionLog, "before_insert", audit_unavailable)
    try:
        for operation in (
            lambda: create(db, editor, dto(**supplied, is_default=True)),
            lambda: set_default(db, editor, current_id),
            lambda: remove(db, editor, current_id),
        ):
            with pytest.raises(RuntimeError, match="fixture audit unavailable"):
                operation()
            db.rollback()
            assert db.get(model, previous_id).is_default
            assert not db.get(model, current_id).is_default
    finally:
        event.remove(StaffActionLog, "before_insert", audit_unavailable)

    assert set_default(db, editor, current_id).is_default
    assert not db.get(model, previous_id).is_default
    remove(db, creator, current_id)
    with pytest.raises(HTTPException) as gone:
        remove(db, creator, current_id)
    assert gone.value.status_code == 404
    history = db.exec(
        select(StaffActionLog)
        .where(
            StaffActionLog.target_type == model.__tablename__,
            StaffActionLog.target_id == current_id,
        )
        .order_by(StaffActionLog.id)
    ).all()
    assert [(row.actor_id, row.actor_type) for row in history] == [
        (str(creator.id), "user"),
        (str(editor.id), "user"),
        (str(creator.id), "user"),
    ]
    assert all(
        row.target_identifier == str(current_id) and row.request_id for row in history
    )
    assert [(row.action, row.before, row.after) for row in history] == [
        (
            "create_model",
            {},
            {
                "actor_id": str(creator.id),
                "fields": sorted(set(supplied) | {"is_default"}),
                "is_default": False,
            },
        ),
        (
            "set_default_model",
            {},
            {"actor_id": str(editor.id), "fields": ["is_default"]},
        ),
        ("delete_model", {}, {"actor_id": str(creator.id), "fields": []}),
    ]

    # A second session may have read the model before deletion. Its stale
    # request must leave both the current default and the history intact.
    repo = {
        LLM: llm_repo,
        EmbeddingModel: embedding_model_repo,
        RerankerModel: reranker_model_repo,
    }[model]
    set_default(db, editor, previous_id)
    with Session(db.get_bind(), expire_on_commit=False) as stale:
        obsolete = create(db, creator, dto(**supplied))
        obsolete_id = obsolete.id
        stale_target = stale.get(model, obsolete_id)
        stale.commit()
        remove(db, creator, obsolete_id)
        last_event = db.exec(
            select(StaffActionLog.id).order_by(StaffActionLog.id.desc()).limit(1)
        ).one()
        with pytest.raises(HTTPException) as missing:
            repo.set_default(stale, stale_target, actor_id=editor.id)
        assert missing.value.status_code == 404
        stale.rollback()
    db.refresh(first)
    assert first.is_default
    assert (
        db.exec(
            select(StaffActionLog.id).where(
                StaffActionLog.target_type == model.__tablename__,
                StaffActionLog.target_id == obsolete_id,
                StaffActionLog.id > last_event,
                StaffActionLog.action == "set_default_model",
            )
        ).all()
        == []
    )
