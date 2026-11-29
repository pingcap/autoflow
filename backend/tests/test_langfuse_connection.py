import asyncio
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import deps
from app.core.config import settings
from app.api.admin_routes import langfuse


@pytest.fixture
def service():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.calls.append((self.path, self.headers.get("Authorization")))
            status, headers, body = self.server.reply
            self.send_response(status)
            for key, val in headers.items():
                self.send_header(key, val)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.calls = []
    server.reply = (200, {}, b'{"data":[{"id":"example-project"}]}')
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def api():
    app = FastAPI()
    app.include_router(langfuse.router)
    app.dependency_overrides[deps.current_superuser] = lambda: object()
    with TestClient(app) as client:
        yield client


def verify(client, host):
    return client.post(
        "/admin/langfuse/test",
        json={
            "host": host,
            "public_key": "fixture-user",
            "secret_key": "fixture-password",
        },
    )


def test_registered_project_check_and_empty_project_list(api, service, monkeypatch):
    server, host = service
    monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [host])
    assert verify(api, host + "/observability/").json() == {
        "success": True,
        "error": "",
    }
    expected = "Basic " + base64.b64encode(b"fixture-user:fixture-password").decode()
    assert server.calls == [("/observability/api/public/projects", expected)]
    server.reply = (200, {}, b'{"data":[]}')
    assert verify(api, host).json() == {
        "success": False,
        "error": langfuse.CHECK_FAILED,
    }


@pytest.mark.parametrize("status", [302, 401, 503])
def test_unsuccessful_checks_return_only_the_fixed_message(
    api, service, monkeypatch, status
):
    server, host = service
    monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [host])
    server.reply = (
        status,
        {"Location": "/moved"},
        b"fixture service maintenance notice",
    )
    result = verify(api, host)
    assert result.status_code == 200
    assert result.json() == {"success": False, "error": langfuse.CHECK_FAILED}
    assert [path for path, _ in server.calls] == ["/api/public/projects"]


def test_registration_is_required_and_validation_hides_input(api, service):
    server, host = service
    assert verify(api, host).json() == {
        "success": False,
        "error": langfuse.CHECK_FAILED,
    }
    assert server.calls == []
    schema = api.get("/openapi.json").json()
    ref = schema["paths"]["/admin/langfuse/test"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]["$ref"]
    assert ref.endswith("/LangfuseSetting")
    response = api.post("/admin/langfuse/test", json={"secret_key": "fixture-password"})
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid Langfuse configuration"}


def test_response_size_and_total_deadline(api, service, monkeypatch):
    _, host = service
    monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [host])
    monkeypatch.setattr(langfuse, "MAX_RESULT_BYTES", 10)
    assert verify(api, host).json() == {
        "success": False,
        "error": langfuse.CHECK_FAILED,
    }

    async def slow(_):
        await asyncio.sleep(1)

    monkeypatch.setattr(langfuse, "CHECK_SECONDS", 0.01)
    monkeypatch.setattr(langfuse, "has_projects", slow)
    assert verify(api, host).json() == {
        "success": False,
        "error": langfuse.CHECK_FAILED,
    }
