import json
from pathlib import Path
from runpy import run_path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.security.cors import add_credentialed_cors


@pytest.mark.parametrize(
    "configured",
    [
        "https://widget.example, http://localhost:4001",
        json.dumps(["https://widget.example/", "http://localhost:4001"]),
    ],
)
def test_exact_origin_environment_formats(monkeypatch, configured):
    monkeypatch.setenv("BACKEND_CORS_ORIGINS", configured)
    settings = Settings(_env_file=None)
    assert [str(origin).rstrip("/") for origin in settings.BACKEND_CORS_ORIGINS] == [
        "https://widget.example",
        "http://localhost:4001",
    ]


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "https://*.example",
        "https://user@widget.example",
        "https://widget.example/embedded",
        "https://widget.example/?page=1",
        "https://widget.example/#link",
        "https://widget.example:99999",
        "https://widget.example\\path",
        "https://widget.example/\n",
        "ftp://widget.example",
    ],
)
def test_cors_requires_bare_http_origins(origin):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, BACKEND_CORS_ORIGINS=[origin])


def test_legacy_regex_alone_leaves_cross_origin_access_disabled():
    with pytest.warns(UserWarning, match="BACKEND_CORS_ORIGIN_REGEXP is ignored"):
        settings = Settings(
            _env_file=None, BACKEND_CORS_ORIGINS=[], BACKEND_CORS_ORIGIN_REGEXP=".*"
        )
    app = FastAPI()
    add_credentialed_cors(app, settings)
    response = TestClient(app).get("/", headers={"Origin": "https://widget.example"})
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize("entrypoint", ["app/api_server.py", "main.py"])
def test_entrypoint_credentialed_origins(monkeypatch, entrypoint):
    with pytest.warns(UserWarning, match="BACKEND_CORS_ORIGIN_REGEXP is ignored"):
        settings = Settings(
            _env_file=None,
            BACKEND_CORS_ORIGINS=["https://widget.example"],
            BACKEND_CORS_ORIGIN_REGEXP=".*",
        )
    monkeypatch.setattr("app.core.config.settings", settings)
    app = run_path(str(Path(__file__).resolve().parents[1] / entrypoint))["app"]
    client = TestClient(app)  # Lifespan requires a database; CORS does not.
    for origin, allowed in [
        ("https://widget.example", True),
        ("https://other.example", False),
    ]:
        preflight = client.options(
            "/",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        assert preflight.status_code == (200 if allowed else 400)
        actual = client.get("/", headers={"Origin": origin})
        for response in (preflight, actual):
            if allowed:
                assert response.headers["access-control-allow-origin"] == origin
                assert response.headers["access-control-allow-credentials"] == "true"
            else:
                assert "access-control-allow-origin" not in response.headers
