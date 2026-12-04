from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from app.api.admin_routes import site_setting
from app.api.routes import index
from app.auth.users import current_superuser, verified_session_user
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
    admin = SimpleNamespace(id=uuid4())

    def session():
        with Session(engine) as db:
            yield db

    app.dependency_overrides[get_db_session] = session
    app.dependency_overrides[current_superuser] = lambda: admin
    app.dependency_overrides[verified_session_user] = lambda: admin
    first, replacement, legacy_default = [uuid4().hex for _ in range(3)]
    name = "langfuse_secret_key"
    definition = default_settings.find_setting(name)
    monkeypatch.setattr(definition, "default", legacy_default)
    monkeypatch.setattr(definition, "client", True)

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
            for marker in (first, replacement, legacy_default):
                assert marker not in response.text and marker not in public.text

        check_view(False)
        assert (
            client.put(
                "/admin/site-settings/langfuse_public_key",
                json={"value": "test-project"},
            ).status_code
            == 204
        )
        for value in (first, replacement, ""):
            response = client.put(f"/admin/site-settings/{name}", json={"value": value})
            assert response.status_code == 204 and not response.content
            check_view(bool(value))
            with Session(engine) as db:
                config = read_runtime_configuration(db)
                assert config.enabled is bool(value) and config.secret_key == value
                assert name not in get_settings_from_db(db)
        with Session(engine) as db:
            logs = db.exec(select(StaffActionLog).order_by(StaffActionLog.id)).all()
            changes = [row for row in logs if row.after["setting"] == name]
            assert [row.after["configured"] for row in changes] == [True, True, False]
            assert all(row.after["actor_id"] == str(admin.id) for row in changes)
            history = str([(row.before, row.after) for row in logs])
            assert all(
                marker not in history for marker in (first, replacement, legacy_default)
            )
        assert name not in proxy.get_db_cache()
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
