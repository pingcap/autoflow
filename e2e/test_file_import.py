"""Exercise file imports against a disposable, migrated TiDB/TiFlash cluster."""

from secrets import token_urlsafe
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastapi_pagination import add_pagination
from fastapi_users.password import PasswordHelper
from sqlalchemy import inspect
from sqlmodel import Session, select

from app.api.admin_routes.knowledge_base import routes
from app.api.admin_routes.knowledge_base.data_source import routes as sources
from app.api.main import api_router
from app.auth.users import auth_backend, fastapi_users
from app.core.config import AdminRole, settings
from app.core.db import engine
from app.models import EmbeddingModel, KnowledgeBase, LLM, StaffActionLog, User
from app.models.chunk import get_kb_chunk_model
from app.models.entity import get_kb_entity_model
from app.models.relationship import get_kb_relationship_model
from app.tasks.knowledge_base import stats_for_knowledge_base


def test_owner_file_import(monkeypatch, tmp_path):
    assert settings.TIDB_HOST == "127.0.0.1" and settings.TIDB_DATABASE == "test"
    password = token_urlsafe(36)
    hashed = PasswordHelper().hash(password)
    owner = User(email="owner@example.org", hashed_password=hashed, is_verified=True)
    admin = User(
        email="admin@example.org",
        hashed_password=hashed,
        is_verified=True,
        is_superuser=True,
    )
    with Session(engine, expire_on_commit=False) as db:
        db.add_all(
            [
                owner,
                admin,
                LLM(
                    name="Local fixture",
                    provider="openai",
                    model="gpt-4o-mini",
                    is_default=True,
                    credentials="offline-fixture",
                ),
                EmbeddingModel(
                    name="Local fixture",
                    provider="openai",
                    model="text-embedding-3-small",
                    is_default=True,
                    credentials="offline-fixture",
                ),
            ]
        )
        db.commit()
        db.add(KnowledgeBase(name="Another user's knowledge base", created_by=admin.id))
        db.add(KnowledgeBase(name="Historical knowledge base"))
        db.commit()

    monkeypatch.setattr(
        settings,
        "ADMIN_ROLE_GRANTS",
        {owner.id: frozenset([AdminRole.KNOWLEDGE_BASE_OPERATOR])},
    )
    monkeypatch.setattr(settings, "LOCAL_FILE_STORAGE_PATH", str(tmp_path))
    created = Mock()
    queued = Mock()
    monkeypatch.setattr(routes.import_documents_for_knowledge_base, "delay", created)
    monkeypatch.setattr(sources.import_documents_from_kb_datasource, "delay", queued)

    app = FastAPI()
    app.include_router(fastapi_users.get_auth_router(auth_backend), prefix="/auth")
    app.include_router(api_router, prefix=settings.API_V1_STR)
    add_pagination(app)
    base = "/api/v1/admin/knowledge_bases"
    with TestClient(app, base_url="https://testserver") as browser:

        def login(account):
            browser.cookies.clear()
            response = browser.post(
                "/auth/login", data={"username": account.email, "password": password}
            )
            assert response.is_success

        login(owner)
        assert browser.get("/api/v1/users/me").json()["admin_roles"] == [
            "knowledge_base_operator"
        ]
        assert browser.get(base).json()["total"] == 0
        response = browser.post(base, json={"name": "Notes"})
        assert response.is_success, response.text
        kid = response.json()["id"]
        assert "data_sources" not in response.json()
        created.assert_called_once_with(kid)
        rows = browser.get(base)
        assert rows.headers["cache-control"] == "private, no-store"
        assert [kb["id"] for kb in rows.json()["items"]] == [kid]

        response = browser.post(
            "/api/v1/admin/uploads",
            files={"files": ("notes.txt", b"notes", "text/plain")},
        )
        assert response.is_success, response.text
        receipt = response.json()[0]
        assert set(receipt) == {"id", "name", "size", "mime_type"}
        source = {
            "name": "Notes",
            "data_source_type": "file",
            "config": [{"file_id": receipt["id"], "file_name": receipt["name"]}],
        }
        response = browser.post(f"{base}/{kid}/datasources", json=source)
        assert response.is_success, response.text
        source_id = response.json()["id"]
        queued.assert_called_once_with(kid, source_id)

        # A failed queue publication may already have reached the worker. Return
        # the committed source ID so clients can reconcile before submitting again.
        queued.side_effect = RuntimeError("broker unavailable")
        partial = browser.post(f"{base}/{kid}/datasources", json=source)
        assert partial.status_code == 409
        with Session(engine) as db:
            committed = db.get(KnowledgeBase, kid).data_sources
            assert len(committed) == 2
            second_id = next(item.id for item in committed if item.id != source_id)
            assert f"Data source #{second_id} was saved" in partial.json()["detail"]

        login(admin)
        assert browser.get(base).json()["total"] == 3
        assert (
            browser.get(f"{base}/{kid}").json()["data_sources"][0]["config"]
            == source["config"]
        )
        login(owner)
        failed_setup = Mock(side_effect=RuntimeError("fixture storage failure"))
        monkeypatch.setattr(routes, "init_kb_tidb_vector_store", failed_setup)
        partial = browser.post(base, json={"name": "Needs administrator attention"})
        assert partial.status_code == 409
        with Session(engine) as db:
            pending = db.exec(
                select(KnowledgeBase).where(
                    KnowledgeBase.name == "Needs administrator attention"
                )
            ).one()
            assert (
                f"Knowledge base #{pending.id} was created" in partial.json()["detail"]
            )
        created.assert_called_once_with(kid)
        monkeypatch.setattr(settings, "ADMIN_ROLE_GRANTS", {})
        assert browser.get(base).status_code == 403

    stats_for_knowledge_base.run(kid)
    with Session(engine) as db:
        kb = db.get(KnowledgeBase, kid)
        assert kb.data_sources_total == 2
        inspector = inspect(engine)
        for model in (
            get_kb_chunk_model,
            get_kb_entity_model,
            get_kb_relationship_model,
        ):
            assert inspector.has_table(model(kb).__tablename__)
        audits = db.exec(
            select(StaffActionLog).where(
                StaffActionLog.action == "attach_knowledge_base_source"
            )
        ).all()
        assert len(audits) == 2
        assert all(
            record.target_id == kid and record.after["actor_id"] == str(owner.id)
            for record in audits
        )
        assert {record.after["data_source_id"] for record in audits} == {
            source_id,
            second_id,
        }
