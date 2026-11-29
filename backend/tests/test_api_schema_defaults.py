import importlib
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.core.config import Environment, Settings, settings


def test_environment_and_schema_defaults(monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("ENABLE_API_DOCS", raising=False)
    config = Settings(_env_file=None)
    assert config.ENVIRONMENT == Environment.PRODUCTION
    assert config.openapi_url is None
    assert config.server_host.startswith("https://")
    assert Settings(_env_file=None, ENVIRONMENT="local").openapi_url is None
    assert (
        Settings(_env_file=None, ENABLE_API_DOCS=True, API_V1_STR="/v2").openapi_url
        == "/v2/openapi.json"
    )


@pytest.mark.parametrize("module_name", ["app.api_server", "main"])
@pytest.mark.parametrize("enabled", [False, True])
def test_server_documentation_routes(module_name, enabled):
    server = importlib.import_module("app.api_server")
    module = importlib.import_module(module_name)
    # Configure the newly constructed app the same way as a process restart.
    try:
        with patch.object(settings, "ENABLE_API_DOCS", enabled):
            importlib.reload(server)
            app = server.app if module is server else importlib.reload(module).app
            client = TestClient(app)
            for path in (
                "/docs",
                "/redoc",
                "/docs/oauth2-redirect",
                settings.API_V1_STR + "/openapi.json",
            ):
                response = client.get(path)
                assert response.status_code == (200 if enabled else 404)
            assert settings.API_V1_STR + "/admin/llms" in app.openapi()["paths"]
    finally:
        importlib.reload(server)
        if module is not server:
            importlib.reload(module)
