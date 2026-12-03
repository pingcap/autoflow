from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlmodel import Field, Session, SQLModel, create_engine

from app.api.admin_routes.evaluation import evaluation_dataset
from app.api.admin_routes.evaluation.models import CreateEvaluationDataset
from app.exceptions import KBNotFound
from app.repositories import knowledge_base
from app.types import MimeTypes


@pytest.mark.parametrize("ownership", ["owner", "other", "unowned", "missing"])
def test_dataset_import_checks_upload_owner_before_opening(ownership, monkeypatch):
    owner = uuid4()
    upload = SimpleNamespace(user_id=owner, mime_type=MimeTypes.CSV, path="fixture.csv")
    if ownership == "other":
        upload.user_id = uuid4()
    elif ownership == "unowned":
        upload.user_id = None
    session = Mock()
    session.get.return_value = None if ownership == "missing" else upload
    storage = Mock()
    storage.open_upload.return_value = BytesIO(b"query,reference\nfixture,reference\n")
    monkeypatch.setattr(evaluation_dataset, "default_file_storage", storage)
    args = (
        CreateEvaluationDataset(name="fixture", upload_id=1),
        session,
        SimpleNamespace(id=owner),
    )
    if ownership == "owner":
        dataset = evaluation_dataset.create_evaluation_dataset(*args)
        assert dataset.user_id == owner
        assert dataset.evaluation_data_list[0].reference == "reference"
        storage.open_upload.assert_called_once_with("fixture.csv")
        session.commit.assert_called_once()
    else:
        with pytest.raises(HTTPException) as exc:
            evaluation_dataset.create_evaluation_dataset(*args)
        assert exc.value.status_code == (404 if ownership == "missing" else 403)
        storage.open_upload.assert_not_called()
        session.add.assert_not_called()


class LookupFixtureKB(SQLModel, table=True):
    id: int = Field(primary_key=True)
    deleted_at: datetime | None = None


def test_ordinary_and_cleanup_knowledge_base_lookups(monkeypatch):
    monkeypatch.setattr(knowledge_base, "KnowledgeBase", LookupFixtureKB)
    engine = create_engine("sqlite://")
    LookupFixtureKB.__table__.create(engine)
    repo = knowledge_base.KnowledgeBaseRepo()
    with Session(engine) as session:
        session.add_all(
            [
                LookupFixtureKB(id=1),
                LookupFixtureKB(id=2, deleted_at=datetime.now(timezone.utc)),
            ]
        )
        session.commit()
        assert repo.must_get(session, 1).id == 1
        assert repo.get(session, 2) is None
        with pytest.raises(KBNotFound):
            repo.must_get(session, 2)
        assert [kb.id for kb in repo.get_by_ids(session, [2, 1])] == [1]
        assert repo.get_by_ids(session, []) == []
        assert repo.must_get(session, 2, show_soft_deleted=True).id == 2
