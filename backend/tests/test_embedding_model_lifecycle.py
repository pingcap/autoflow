from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlmodel import Session, create_engine, select, text

from app.api.admin_routes.embedding_model.models import EmbeddingModelCreate
from app.api.admin_routes.embedding_model.routes import (
    create_embedding_model,
    delete_embedding_model,
    set_default_embedding_model,
)
from app.models import EmbeddingModel, StaffActionLog
from app.rag.embeddings.provider import EmbeddingProvider


ADMIN = SimpleNamespace(id=uuid4())


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        EmbeddingModel.__table__.create(conn)
        StaffActionLog.__table__.create(conn)
        conn.exec_driver_sql(
            "CREATE TABLE knowledge_bases (id INTEGER PRIMARY KEY, embedding_model_id INTEGER, deleted_at DATETIME,"
            " FOREIGN KEY (embedding_model_id) REFERENCES embedding_models(id))"
        )
    with Session(engine) as session:
        for model_id in (1, 2, 3):
            session.add(
                EmbeddingModel(
                    id=model_id,
                    name=f"model-{model_id}",
                    provider=EmbeddingProvider.OPENAI,
                    model="fixture",
                    is_default=model_id == 1,
                )
            )
        session.commit()
        yield session
    engine.dispose()


@pytest.mark.parametrize("deleted_at", [None, "2026-01-01"])
def test_referenced_model_is_preserved_until_knowledge_base_purge(db, deleted_at):
    db.execute(
        text("INSERT INTO knowledge_bases VALUES (10, 2, :deleted)"),
        {"deleted": deleted_at},
    )
    db.commit()
    with pytest.raises(HTTPException) as error:
        delete_embedding_model(db, ADMIN, 2)
    assert error.value.status_code == 409
    assert db.get(EmbeddingModel, 2) is not None
    assert (
        db.execute(
            text("SELECT embedding_model_id FROM knowledge_bases WHERE id=10")
        ).scalar_one()
        == 2
    )


def test_legacy_null_reference_protects_only_the_current_default(db):
    db.execute(text("INSERT INTO knowledge_bases VALUES (10, NULL, NULL)"))
    db.commit()
    with pytest.raises(HTTPException) as error:
        delete_embedding_model(db, ADMIN, 1)
    assert error.value.status_code == 409
    delete_embedding_model(db, ADMIN, 2)
    assert db.exec(select(EmbeddingModel.id).order_by(EmbeddingModel.id)).all() == [
        1,
        3,
    ]
    assert (
        db.execute(
            text("SELECT embedding_model_id FROM knowledge_bases WHERE id=10")
        ).scalar_one()
        is None
    )


def test_unused_default_can_be_removed_and_repeated_delete_returns_not_found(db):
    delete_embedding_model(db, ADMIN, 1)
    with pytest.raises(HTTPException) as error:
        delete_embedding_model(db, ADMIN, 1)
    assert error.value.status_code == 404


def model_settings(is_default=False):
    return EmbeddingModelCreate(
        name="new",
        provider=EmbeddingProvider.OPENAI,
        model="fixture",
        vector_dimension=32,
        config={},
        credentials="test-only-embedding-credential",
        is_default=is_default,
    )


def default_ids(db):
    return db.exec(select(EmbeddingModel.id).where(EmbeddingModel.is_default)).all()


@pytest.mark.parametrize("deleted_at", [None, "2026-01-01"])
def test_legacy_reference_prevents_replacing_default_via_either_route(db, deleted_at):
    db.execute(
        text("INSERT INTO knowledge_bases VALUES (10, NULL, :deleted)"),
        {"deleted": deleted_at},
    )
    db.commit()
    assert set_default_embedding_model(db, ADMIN, 1).id == 1
    with pytest.raises(HTTPException) as change:
        set_default_embedding_model(db, ADMIN, 2)
    with pytest.raises(HTTPException) as create:
        create_embedding_model(db, ADMIN, model_settings(is_default=True))
    assert change.value.status_code == create.value.status_code == 409
    assert default_ids(db) == [1]
    assert db.exec(select(EmbeddingModel.id).order_by(EmbeddingModel.id)).all() == [
        1,
        2,
        3,
    ]
    assert not create_embedding_model(db, ADMIN, model_settings()).is_default


def test_explicit_reference_allows_setting_and_creating_a_new_default(db):
    db.execute(text("INSERT INTO knowledge_bases VALUES (10, 1, NULL)"))
    db.commit()
    assert set_default_embedding_model(db, ADMIN, 2).is_default
    assert default_ids(db) == [2]
    created = create_embedding_model(db, ADMIN, model_settings(is_default=True))
    assert default_ids(db) == [created.id]
    assert (
        db.execute(text("SELECT embedding_model_id FROM knowledge_bases")).scalar_one()
        == 1
    )


def test_first_model_can_restore_a_missing_default_for_a_legacy_knowledge_base(db):
    db.execute(text("DELETE FROM embedding_models"))
    db.execute(text("INSERT INTO knowledge_bases VALUES (10, NULL, NULL)"))
    db.commit()
    first = create_embedding_model(db, ADMIN, model_settings())
    assert default_ids(db) == [first.id]
