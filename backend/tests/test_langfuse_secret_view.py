from types import SimpleNamespace
from typing import get_args
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from app.api.admin_routes import langfuse, site_setting
from app.api.deps import AdminSessionDep
from app.api.routes import index
from app.auth.users import current_superuser
from app.core.db import get_db_session
from app.models import SiteSetting, StaffActionLog
from app.security.langfuse_settings import has_saved_secret, read_runtime_configuration
from app.site_settings import SiteSettingProxy, default_settings, get_settings_from_db


@pytest.fixture
def engine():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SiteSetting.__table__.create(engine)
    StaffActionLog.__table__.create(engine)
    yield engine
    engine.dispose()


def test_secret_lifecycle_through_settings_routes(engine, monkeypatch):
    proxy = SiteSettingProxy()
    monkeypatch.setattr("app.site_settings.engine", engine)
    monkeypatch.setattr(site_setting, "SiteSetting", proxy)
    monkeypatch.setattr(index, "SiteSetting", proxy)
    app = FastAPI()
    app.include_router(site_setting.router)
    app.include_router(index.router)
    app.include_router(langfuse.router)
    admin = SimpleNamespace(id=uuid4())

    def session():
        with Session(engine) as db:
            yield db

    app.dependency_overrides[get_db_session] = session
    app.dependency_overrides[current_superuser] = lambda: admin
    app.dependency_overrides[get_args(AdminSessionDep)[1].dependency] = lambda: admin
    first, replacement, legacy_default = [uuid4().hex for _ in range(3)]
    name = "langfuse_secret_key"
    definition = default_settings.find_setting(name)
    monkeypatch.setattr(definition, "default", legacy_default)
    monkeypatch.setattr(definition, "client", True)
    monkeypatch.setattr(default_settings.find_setting("langfuse_host"), "client", True)
    monkeypatch.setattr(
        default_settings.find_setting("langfuse_public_key"), "client", True
    )

    with TestClient(app) as client:

        def check_view(configured):
            response = client.get("/admin/site-settings")
            assert response.status_code == 200
            assert response.headers["Cache-Control"] == "no-store"
            item = response.json()[name]
            assert item["value"] is None and item["default"] == ""
            assert item["configured"] is configured and item["client"] is False
            public = client.get("/site-config")
            assert public.status_code == 200 and name not in public.json()
            assert "langfuse_host" not in public.json()
            assert "langfuse_public_key" not in public.json()
            for marker in (first, replacement, legacy_default):
                assert marker not in response.text and marker not in public.text

        check_view(False)
        with Session(engine) as db:
            db.add(SiteSetting(name=name, data_type="str", value=first))
            db.commit()
        check_view(True)
        for value in (replacement, ""):
            current = client.get("/admin/langfuse").json()
            payload = {
                "host": current["host"],
                "public_key": "test-project",
                "revision": current["revision"],
            }
            payload.update({"secret_key": value} if value else {"clear_secret": True})
            response = client.put("/admin/langfuse", json=payload)
            assert response.status_code == 200 and all(
                marker not in response.text for marker in (first, replacement)
            )
            catalog = client.get("/admin/site-settings").json()
            assert catalog["langfuse_public_key"]["value"] == "test-project"
            assert catalog["langfuse_host"]["value"] == current["host"]
            check_view(bool(value))
            with Session(engine) as db:
                config = read_runtime_configuration(db)
                assert config.enabled is bool(value) and config.secret_key == value
                assert {name, "langfuse_config_v1"}.isdisjoint(get_settings_from_db(db))
        with Session(engine) as db:
            logs = db.exec(select(StaffActionLog).order_by(StaffActionLog.id)).all()
            assert [row.after["configured"] for row in logs] == [True, False]
            assert all(row.after["actor_id"] == str(admin.id) for row in logs)
            history = str([(row.before, row.after) for row in logs])
            assert all(
                marker not in history for marker in (first, replacement, legacy_default)
            )
        assert {name, "langfuse_config_v1"}.isdisjoint(proxy.get_db_cache())
        with pytest.raises(ValueError):
            proxy.get_setting(name)


@pytest.mark.parametrize(
    "value, configured",
    [
        (None, False),
        ("", False),
        (42, False),
        ({"key": "example"}, False),
        ('測"試', True),
    ],
)
def test_presence_of_existing_json_credentials(engine, value, configured):
    with Session(engine) as db:
        db.add(SiteSetting(name="langfuse_secret_key", data_type="str", value=value))
        db.add(
            SiteSetting(
                name="unlisted_private_setting", data_type="str", value="fixture"
            )
        )
        db.commit()
        assert has_saved_secret(db) is configured
        assert get_settings_from_db(db) == {}


def test_failed_audit_preserves_previous_credential(engine, monkeypatch):
    from fastapi import Response
    from app.security.langfuse_settings import LangfuseUpdate, read_public_configuration
    from app.api.admin_routes.langfuse import update_langfuse

    actor = SimpleNamespace(id=uuid4())
    with Session(engine) as session:
        old = update_langfuse(
            actor,
            session,
            LangfuseUpdate(
                host="https://cloud.langfuse.com",
                public_key="project",
                secret_key="old-fixture",
                revision="legacy",
            ),
            Response(),
        )

    def unavailable(*args, **kwargs):
        raise RuntimeError("audit storage unavailable")

    monkeypatch.setattr(langfuse, "create_staff_action_log", unavailable)
    with (
        Session(engine) as session,
        pytest.raises(RuntimeError, match="audit storage unavailable"),
    ):
        update_langfuse(
            actor,
            session,
            LangfuseUpdate(
                host=old["host"],
                public_key="project",
                secret_key="new-fixture",
                revision=old["revision"],
            ),
            Response(),
        )
    with Session(engine) as session:
        assert read_public_configuration(session)["revision"] == old["revision"]
        assert read_runtime_configuration(session).secret_key == "old-fixture"
