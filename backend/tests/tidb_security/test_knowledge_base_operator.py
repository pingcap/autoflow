from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.api.admin_routes import upload
from app.api.admin_routes.knowledge_base import routes
from app.api.admin_routes.knowledge_base.data_source import routes as sources
from app.api.main import api_router
from app.auth.users import verified_browser_user
from app.core.config import AdminRole, settings
from app.core.db import get_db_async_session, get_db_session
from app.models import DataSource, EmbeddingModel, KnowledgeBase, LLM, User


def test_file_operator_imports_only_into_owned_knowledge_bases(
    database, monkeypatch, tmp_path
):
    def account(name, admin=False):
        return User(
            id=uuid4(),
            email=f"{name}@example.org",
            hashed_password="fixture",
            is_active=True,
            is_verified=True,
            is_superuser=admin,
        )

    owner, peer, admin = account("owner"), account("peer"), account("admin", True)
    with Session(database, expire_on_commit=False) as db:
        db.add_all(
            [
                owner,
                peer,
                admin,
                LLM(
                    name="default", provider="openai", model="fixture", is_default=True
                ),
                EmbeddingModel(
                    name="default", provider="openai", model="fixture", is_default=True
                ),
            ]
        )
        db.commit()
        legacy = KnowledgeBase(name="Legacy")
        other = KnowledgeBase(name="Other", created_by=peer.id)
        db.add_all([legacy, other])
        db.commit()

    def session():
        with Session(database) as db:
            yield db

    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    actor = owner
    app.dependency_overrides[verified_browser_user] = lambda: actor
    app.dependency_overrides[get_db_session] = session
    app.dependency_overrides[get_db_async_session] = lambda: None
    role = frozenset([AdminRole.KNOWLEDGE_BASE_OPERATOR])
    monkeypatch.setattr(settings, "ADMIN_ROLE_GRANTS", {owner.id: role, peer.id: role})
    monkeypatch.setattr(settings, "LOCAL_FILE_STORAGE_PATH", str(tmp_path))
    monkeypatch.setattr(
        upload, "SiteSetting", SimpleNamespace(max_upload_file_size=4096)
    )
    # Exercise the real routes and storage without starting a model or indexing worker.
    for name in ("init_kb_tidb_vector_store", "init_kb_tidb_graph_store"):
        monkeypatch.setattr(routes, name, Mock())
    monkeypatch.setattr(routes.import_documents_for_knowledge_base, "delay", Mock())
    queued = Mock()
    monkeypatch.setattr(sources.import_documents_from_kb_datasource, "delay", queued)

    base = "/api/v1/admin/knowledge_bases"
    with TestClient(app) as client:
        result = client.post(base, json={"name": "Owner files"})
        assert result.status_code == 200, result.text
        assert "embedding_model" not in result.json()
        own_id = result.json()["id"]
        query = client.get(base, params={"size": 1, "page": 1}).json()
        assert query["total"] == 1
        assert [item["id"] for item in query["items"]] == [own_id]
        assert client.get(base, params={"size": 1, "page": 2}).json()["items"] == []
        own = client.get(f"{base}/{own_id}")
        assert own.status_code == 200 and own.json()["id"] == own_id
        assert "data_sources" not in own.json()
        for hidden in (other.id, legacy.id, 999999):
            assert client.get(f"{base}/{hidden}").status_code == 404

        files = "/api/v1/admin/uploads"
        attachment = client.post(
            files, files={"files": ("notes.txt", b"meeting notes", "text/plain")}
        )
        assert attachment.status_code == 200, attachment.text
        file_id = attachment.json()[0]["id"]
        item = {
            "name": "Notes",
            "data_source_type": "file",
            "config": [{"file_id": file_id, "file_name": "notes.txt"}],
        }
        imported = client.post(f"{base}/{own_id}/datasources", json=item)
        assert imported.status_code == 200, imported.text
        queued.assert_called_once_with(own_id, imported.json()["id"])

        assert (
            client.post(f"{base}/{other.id}/datasources", json=item).status_code == 404
        )
        actor = peer
        assert (
            client.post(f"{base}/{other.id}/datasources", json=item).status_code == 404
        )
        actor = owner
        assert client.delete(f"{base}/{own_id}").status_code == 403
        assert client.get("/api/v1/admin/llms").status_code == 403
        assert (
            client.post(base, json={"name": "Custom", "llm_id": 1}).status_code == 403
        )
        web = {
            "name": "Website",
            "data_source_type": "web_single_page",
            "config": {"urls": ["https://example.org/"]},
        }
        assert client.post(f"{base}/{own_id}/datasources", json=web).status_code == 403
        assert (
            client.post(
                base, json={"name": "Website", "data_sources": [web]}
            ).status_code
            == 403
        )
        queued.assert_called_once()

        nested = client.post(
            base, json={"name": "Notes folder", "data_sources": [item]}
        )
        assert nested.status_code == 200, nested.text
        nested_id = nested.json()["id"]

        monkeypatch.setattr(settings, "ADMIN_ROLE_GRANTS", {})
        assert client.get(base).status_code == 403
        assert client.post(f"{base}/{own_id}/datasources", json=item).status_code == 403
        actor = admin
        nested_detail = client.get(f"{base}/{nested_id}").json()
        assert nested_detail["data_sources"][0]["config"] == item["config"]
        assert client.get(f"{base}/{legacy.id}").status_code == 200
        assert client.get(base).json()["total"] == 4
        detail = client.get(f"{base}/{own_id}").json()
        assert [source["id"] for source in detail["data_sources"]] == [
            imported.json()["id"]
        ]

    with Session(database) as db:
        assert db.get(KnowledgeBase, own_id).created_by == owner.id
        assert len(db.exec(select(DataSource)).all()) == 2
