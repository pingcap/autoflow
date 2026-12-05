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
        with (
            patch.object(settings, "ENABLE_API_DOCS", enabled),
            patch.object(settings, "ENVIRONMENT", Environment.PRODUCTION),
        ):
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
                policy = response.headers["Content-Security-Policy"]
                assert "frame-ancestors 'none'" in policy
                assert ("default-src 'none'" in policy) == (
                    not enabled or path == settings.openapi_url
                )
                assert (
                    response.headers["Strict-Transport-Security"] == "max-age=31536000"
                )
                assert response.headers["X-Frame-Options"] == "DENY"
                assert response.headers["X-Content-Type-Options"] == "nosniff"
            assert settings.API_V1_STR + "/admin/llms" in app.openapi()["paths"]
    finally:
        importlib.reload(server)
        if module is not server:
            importlib.reload(module)


def test_deployed_api_headers_on_errors_and_streams(monkeypatch):
    from fastapi.responses import StreamingResponse

    from app.security.api_headers import ApiApplication

    app = ApiApplication()

    @app.get("/stream")
    def stream():
        return StreamingResponse(iter([b"first", b"second"]), media_type="text/plain")

    @app.get("/error")
    def error():
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(settings, "ENVIRONMENT", Environment.STAGING)
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/stream").content == b"firstsecond"
        response = client.get("/error")
        assert response.status_code == 500
        assert "default-src 'none'" in response.headers["Content-Security-Policy"]
        monkeypatch.setattr(settings, "ENVIRONMENT", Environment.LOCAL)
        assert "Strict-Transport-Security" not in client.get("/stream").headers
