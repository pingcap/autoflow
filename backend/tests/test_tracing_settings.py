import secrets

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlmodel import Session, create_engine

import app.site_settings as settings
from app.api.admin_routes import site_setting
from app.auth.users import current_superuser
from app.core.db import get_db_session
from app.models import SiteSetting as StoredSetting


@pytest.fixture
def site(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'settings.db'}")
    StoredSetting.__table__.create(engine)
    proxy = settings.SiteSettingProxy()
    monkeypatch.setattr(settings, "engine", engine)
    monkeypatch.setattr(site_setting, "SiteSetting", proxy)
    app = FastAPI()
    app.include_router(site_setting.router)

    def session():
        with Session(engine) as db:
            yield db

    app.dependency_overrides[get_db_session] = session
    with TestClient(app) as client:
        yield client, proxy, engine
    engine.dispose()


def test_admin_and_runtime_tracing_settings(site, monkeypatch):
    client, proxy, _ = site
    path = "/admin/site-settings"
    key = settings.LANGFUSE_SECRET
    assert client.get(path).status_code == 401
    client.app.dependency_overrides[current_superuser] = lambda: object()
    monkeypatch.setattr(settings.default_settings.langfuse_secret_key, "default", "")
    assert client.get(path).json()[key]["configured"] is False

    replacements = [secrets.token_urlsafe(), secrets.token_urlsafe()]
    for value in [*replacements, ""]:
        saved = client.put(f"{path}/{key}", json={"value": value})
        assert saved.status_code == 204
        assert saved.content == b""

        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        field = response.json()[key]
        assert field["configured"] is bool(value)
        assert field["value"] is None
        assert field["default"] == ""
        assert field["client"] is False
        assert all(previous not in response.text for previous in replacements)
        assert key not in proxy.get_db_cache()
        assert key not in proxy.get_client_settings()
        assert proxy.langfuse_secret_key == value

    assert client.put(f"{path}/title", json={"value": "Test site"}).status_code == 204
    # A fresh worker reads the updated value regardless of timestamp precision.
    assert settings.SiteSettingProxy().get_client_settings()["title"] == "Test site"


def test_legacy_defaults_and_explicit_removal(site, monkeypatch):
    client, proxy, engine = site
    key = settings.LANGFUSE_SECRET
    custom_default = secrets.token_urlsafe()
    default = settings.default_settings.langfuse_secret_key
    monkeypatch.setattr(default, "default", custom_default)
    monkeypatch.setattr(default, "client", True)
    client.app.dependency_overrides[current_superuser] = lambda: object()
    path = "/admin/site-settings"

    def check_default():
        response = client.get(path)
        assert response.json()[key]["configured"] is True
        assert custom_default not in response.text
        assert key not in proxy.get_client_settings()
        assert proxy.langfuse_secret_key == custom_default

    check_default()
    assert client.put(f"{path}/{key}", json={"value": ""}).status_code == 204
    assert client.get(path).json()[key]["configured"] is False
    assert proxy.langfuse_secret_key == ""
    with Session(engine) as db:
        db.execute(
            update(StoredSetting).where(StoredSetting.name == key).values(value=None)
        )
        db.commit()
    check_default()
