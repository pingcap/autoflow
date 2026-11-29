import asyncio

from app.auth.users import cookie_transport, get_database_strategy
from app.core.config import Settings, settings


def test_session_uses_one_day_default(monkeypatch):
    monkeypatch.delenv("SESSION_COOKIE_MAX_AGE", raising=False)
    config = Settings(_env_file=None)
    assert config.SESSION_COOKIE_MAX_AGE == 24 * 60 * 60


def test_browser_and_server_use_configured_lifetime(monkeypatch):
    lifetime = settings.SESSION_COOKIE_MAX_AGE
    response = asyncio.run(cookie_transport.get_login_response("test-session"))
    assert f"Max-Age={lifetime};" in response.headers["set-cookie"]
    assert get_database_strategy(None).lifetime_seconds == lifetime

    monkeypatch.setenv("SESSION_COOKIE_MAX_AGE", "7200")
    assert Settings(_env_file=None).SESSION_COOKIE_MAX_AGE == 7200
