from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine

from app.api import deps
from app.api.admin_routes.knowledge_base import routes as knowledge_bases
from app.api.admin_routes.knowledge_base.data_source import routes as sources
from app.core.config import settings
from app.models import Upload
from app.rag.datasource.file import FileDataSource, FileUploadUnavailable


@pytest.fixture
def files(tmp_path, monkeypatch):
    owner, colleague = uuid4(), uuid4()
    db = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Upload.__table__.create(db)
    monkeypatch.setattr(settings, "LOCAL_FILE_STORAGE_PATH", str(tmp_path))
    folder = tmp_path / "uploads"
    folder.mkdir()
    with Session(db) as session:
        for file_id, operator in [(1, owner), (2, colleague), (3, None)]:
            name = f"guide-{file_id}.txt"
            (folder / name).write_bytes(b"Guide")
            session.add(
                Upload(
                    id=file_id,
                    name=name,
                    path=f"uploads/{name}",
                    mime_type="text/plain",
                    user_id=operator,
                )
            )
        session.commit()
    yield db, owner
    db.dispose()


@pytest.mark.parametrize(
    "owner_known,ids,allowed",
    [
        (True, [1], True),
        (True, [1, 2], False),
        (True, [3], False),
        (True, [999], False),
        (False, [3], False),
    ],
)
def test_loader_checks_entire_batch_before_first_document(
    files, owner_known, ids, allowed
):
    db, owner = files
    with Session(db) as session:
        source = FileDataSource(
            session, 8, 9, owner if owner_known else None, [{"file_id": i} for i in ids]
        )
        if allowed:
            (doc,) = source.load_documents()
            assert doc.source_uri == "uploads/guide-1.txt"
            assert doc.data_source_id == 9 and doc.content == b"Guide"
        else:
            with pytest.raises(FileUploadUnavailable):
                next(source.load_documents())


@pytest.mark.parametrize("nested", [False, True])
def test_registration_validates_all_uploads_before_persisting(
    files, monkeypatch, nested
):
    db, owner = files
    app = FastAPI()
    app.include_router(knowledge_bases.operator_router)
    app.include_router(sources.operator_router)

    def session():
        with Session(db) as s:
            yield s

    app.dependency_overrides[deps.get_db_session] = session
    app.dependency_overrides[deps.knowledge_base_operator] = lambda: SimpleNamespace(
        id=owner, is_superuser=True
    )
    monkeypatch.setattr(
        sources.knowledge_base_repo,
        "must_get",
        lambda *args, **kwargs: SimpleNamespace(id=8),
    )

    def add(session, kb, item, *, actor_id):
        assert actor_id == owner
        assert item.user_id == owner
        item.id = 9
        return item

    save = Mock(side_effect=add)
    monkeypatch.setattr(sources.knowledge_base_repo, "add_kb_datasource", save)
    create = Mock()
    monkeypatch.setattr(knowledge_bases.knowledge_base_repo, "create", create)
    queue = Mock()
    monkeypatch.setattr(sources.import_documents_from_kb_datasource, "delay", queue)

    def item(file_id):
        return {
            "name": "Docs",
            "data_source_type": "file",
            "config": [{"file_id": file_id, "file_name": "Guide"}],
        }

    with TestClient(app) as client:
        path = (
            "/admin/knowledge_bases"
            if nested
            else "/admin/knowledge_bases/8/datasources"
        )
        for unavailable in (2, 3, 999):
            body = (
                {"name": "KB", "data_sources": [item(1), item(unavailable)]}
                if nested
                else item(unavailable)
            )
            res = client.post(path, json=body)
            assert res.status_code == 404
            assert res.json()["detail"] == "One or more uploads are unavailable"
        save.assert_not_called()
        create.assert_not_called()
        queue.assert_not_called()
        if not nested:
            res = client.post(path, json=item(1))
            assert res.status_code == 200
            assert res.json()["config"] == item(1)["config"]
            queue.assert_called_once_with(8, 9)
