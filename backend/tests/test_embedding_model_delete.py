import pytest
from fastapi import HTTPException
from sqlmodel import Session, create_engine, select, text

from app.api.admin_routes.embedding_model.routes import delete_embedding_model
from app.models import EmbeddingModel
from app.rag.embeddings.provider import EmbeddingProvider


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        EmbeddingModel.__table__.create(conn)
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
        delete_embedding_model(db, None, 2)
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
        delete_embedding_model(db, None, 1)
    assert error.value.status_code == 409
    delete_embedding_model(db, None, 2)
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
    delete_embedding_model(db, None, 1)
    with pytest.raises(HTTPException) as error:
        delete_embedding_model(db, None, 1)
    assert error.value.status_code == 404
