from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlmodel import Session, create_engine, select

from app.api.admin_routes import site_setting as admin_settings
from app.api.admin_routes.site_setting import SettingUpdate, update_site_setting
from app.models import SiteSetting as StoredSetting, StaffActionLog
from app.site_settings import SiteSetting, SiteSettingProxy, default_settings


@pytest.mark.parametrize(
    "name", ["uncatalogued", "setting_groups", "load_default_from_yaml"]
)
def test_only_registered_names_reach_storage(name):
    assert not SiteSetting.setting_exists(name)
    with pytest.raises(AttributeError):
        SiteSetting.get_setting(name)
    with pytest.raises(AttributeError):
        SiteSetting.update_setting(None, name, "Example")
    with pytest.raises(HTTPException) as exc:
        update_site_setting(None, None, name, SettingUpdate(value="Example"))
    assert exc.value.status_code == 404


def test_registered_names_and_existing_update_behavior(monkeypatch):
    for group in default_settings.setting_groups.values():
        for setting in group:
            assert default_settings.find_setting(setting.name) is setting
            assert SiteSetting.setting_exists(setting.name)
    proxy = SiteSettingProxy()
    monkeypatch.setattr(admin_settings, "SiteSetting", proxy)
    engine = create_engine("sqlite://")
    StoredSetting.__table__.create(engine)
    StaffActionLog.__table__.create(engine)
    monkeypatch.setattr("app.site_settings.engine", engine)
    actor = SimpleNamespace(id=uuid4())
    with Session(engine) as session:
        update_site_setting(session, actor, "title", SettingUpdate(value="Example"))
        assert proxy.get_setting("title") == "Example"
        with pytest.raises(HTTPException) as exc:
            update_site_setting(session, actor, "title", SettingUpdate(value=[]))
        assert exc.value.status_code == 400
        assert proxy.get_setting("title") == "Example"
        event = session.exec(select(StaffActionLog)).one()
        assert (event.action, event.target_type) == (
            "update_site_setting",
            "site_settings",
        )
        assert event.target_id == session.exec(select(StoredSetting)).one().id
        assert event.before == {}
        assert event.after == {"actor_id": str(actor.id), "setting": "title"}
    engine.dispose()
