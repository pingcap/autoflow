import asyncio
from types import SimpleNamespace
from uuid import uuid4
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Barrier, Thread

import pytest
from fastapi import HTTPException
from sqlmodel import Session, create_engine, select

from app.api.admin_routes.site_setting import SettingUpdate, update_site_setting
from app.core.config import settings
from app.models import SiteSetting, StaffActionLog
from app.security.langfuse_settings import (
    DEFAULT_HOST,
    RuntimeConfiguration,
    read_runtime_configuration,
)
from app.utils.chat_streaming import ChatStreamingResponse
from app.utils.langfuse_instrumentor import BoundLangfuseInstrumentor
from app.utils.tracing import LangfuseContextManager


@pytest.fixture
def db(monkeypatch):
    engine = create_engine("sqlite://")
    SiteSetting.__table__.create(engine)
    StaffActionLog.__table__.create(engine)
    monkeypatch.setattr("app.site_settings.engine", engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def save(db, name, value):
    update_site_setting(
        db, SimpleNamespace(id=uuid4()), "langfuse_" + name, SettingUpdate(value=value)
    )


def test_registered_service_and_subpath_work_at_save_and_read(db, monkeypatch):
    host = "https://tracing.example.test:8443"
    monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [host])
    save(db, "host", host + "/team/")
    save(db, "public_key", "test-project")
    save(db, "secret_key", "test-credential")
    value = read_runtime_configuration(db)
    assert value.host == host + "/team" and value.enabled
    assert "test-credential" not in repr(value)
    save(db, "secret_key", "")
    assert not read_runtime_configuration(db).enabled


@pytest.mark.parametrize(
    "host",
    [
        "https://unregistered.example.test",
        "https://cloud.langfuse.com:8443",
        DEFAULT_HOST + "/?project=1",
    ],
)
def test_unregistered_or_invalid_host_leaves_existing_setting_intact(db, host):
    save(db, "host", DEFAULT_HOST)
    with pytest.raises(HTTPException) as failure:
        save(db, "host", host)
    assert failure.value.status_code == 400
    assert host not in str(failure.value.detail)
    assert (
        db.exec(
            select(SiteSetting.value).where(SiteSetting.name == "langfuse_host")
        ).one()
        == DEFAULT_HOST
    )


def test_revoking_an_origin_disables_existing_configuration(db, monkeypatch):
    host = "https://traces.example.test"
    monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [host])
    for key, value in [
        ("host", host),
        ("public_key", "fixture"),
        ("secret_key", "fixture"),
    ]:
        save(db, key, value)
    assert read_runtime_configuration(db).enabled
    monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [])
    assert read_runtime_configuration(db) == RuntimeConfiguration()
    manager = LangfuseContextManager(None)
    with manager.observe(trace_name="offline") as trace:
        trace.update(input="fixture")
        with manager.span() as span:
            span.end(output="fixture")
    assert manager.trace_url is None and manager.trace_id is None


@contextmanager
def collector():
    batches = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            batches.append(
                (
                    self.path,
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                )
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", batches
        finally:
            server.shutdown()
            thread.join(2)


def test_overlapping_traces_use_the_selected_registered_collectors(monkeypatch):
    barrier = Barrier(2)

    def trace(host, label):
        config = RuntimeConfiguration(host, "fixture-public", "fixture-secret")
        instrumentor = BoundLangfuseInstrumentor(config)
        with LangfuseContextManager(instrumentor).observe(trace_name=label) as entry:
            barrier.wait(timeout=5)
            entry.update(input=label)
        assert instrumentor._http.is_closed

    with collector() as (a, first), collector() as (b, second):
        monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [a, b])
        with ThreadPoolExecutor(2) as pool:
            left = pool.submit(trace, a + "/team", "fixture-first")
            right = pool.submit(trace, b, "fixture-second")
            left.result(timeout=12)
            right.result(timeout=12)
        assert first and second
        assert all(path == "/team/api/public/ingestion" for path, _ in first)
        assert all(path == "/api/public/ingestion" for path, _ in second)
        assert "fixture-first" in json.dumps(
            first
        ) and "fixture-second" not in json.dumps(first)
        assert "fixture-second" in json.dumps(
            second
        ) and "fixture-first" not in json.dumps(second)


def test_stream_closes_in_its_own_context_on_disconnect():
    from contextvars import ContextVar

    label = ContextVar("label", default="")
    closed = []

    def body():
        token = label.set("fixture")
        try:
            yield "first"
            assert label.get() == "fixture"
            yield "second"
        finally:
            closed.append(label.get())
            label.reset(token)

    async def run():
        from starlette.requests import ClientDisconnect

        response = ChatStreamingResponse(
            body(), on_close=lambda: closed.append("released")
        )
        sent = []

        async def send(message):
            if message["type"] == "http.response.body":
                sent.append(message["body"])
                if len(sent) == 2:
                    raise OSError("disconnected")

        async def receive():
            raise AssertionError("ASGI 2.4 detects disconnect on send")

        with pytest.raises(ClientDisconnect):
            await response(
                {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send
            )
        assert sent == [b"first", b"second"]

    asyncio.run(run())
    assert closed == ["fixture", "released"] and label.get() == ""


def test_sensitive_writes_require_the_verified_session_for_the_same_administrator():
    from app.api.admin_routes.site_setting import site_setting_editor

    admin = SimpleNamespace(id=uuid4())
    assert site_setting_editor("langfuse_host", admin, admin) is admin
    assert site_setting_editor("title", admin, None) is admin
    for name in ("langfuse_host", "langfuse_secret_key", "langfuse_public_key"):
        with pytest.raises(HTTPException) as failure:
            site_setting_editor(name, admin, None)
        assert failure.value.status_code == 403


def test_operator_view_reports_unregistered_legacy_host_and_audits_repairs(
    db, monkeypatch
):
    from app.site_settings import SiteSettingProxy

    host = "https://previous.example.test"
    monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [host])
    save(db, "host", host + "/trace")
    save(db, "secret_key", "fixture-private-value")
    monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [])
    view = SiteSettingProxy().get_all_settings(force_check_db_cache=True)[
        "langfuse_host"
    ]
    assert view.value == "" and "Tracing is disabled" in view.description
    save(db, "host", DEFAULT_HOST)
    rows = db.exec(select(StaffActionLog).order_by(StaffActionLog.id)).all()
    assert len(rows) == 3
    assert rows[0].after["origin"] == host
    assert (
        rows[2].before == {"origin": None} and rows[2].after["origin"] == DEFAULT_HOST
    )
    assert all(row.after["actor_id"] for row in rows)
    assert "fixture-private-value" not in str([(row.before, row.after) for row in rows])


def test_cloud_collectors_require_pinned_public_addresses():
    from app.security.langfuse_http import langfuse_http_client
    from app.security.crawl_http import PinnedNetworkBackend

    with langfuse_http_client(DEFAULT_HOST) as client:
        delegate = client._transport.network.delegate
        assert isinstance(delegate, PinnedNetworkBackend) and not delegate.allow_private


def test_trace_socket_wrapper_preserves_tls_certificate_and_hostname_checks(
    tmp_path, monkeypatch
):
    from datetime import datetime, timedelta, timezone
    import ssl
    import httpx
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
    from app.security.langfuse_http import langfuse_http_client

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    certfile, keyfile = tmp_path / "certificate.pem", tmp_path / "key.pem"
    certfile.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    keyfile.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"valid TLS")

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile, keyfile)
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host = f"https://localhost:{httpd.server_port}"
    wrong = f"https://127.0.0.1:{httpd.server_port}"
    monkeypatch.setattr(settings, "LANGFUSE_ALLOWED_ORIGINS", [host, wrong])
    try:
        with langfuse_http_client(host) as client:
            with pytest.raises(httpx.ConnectError):
                client.get(host)  # An unknown certificate is not accepted.
            assert not client._transport.network.streams
        for url, valid in [(host, True), (wrong, False)]:
            with langfuse_http_client(url) as client:
                client._transport._pool._ssl_context = ssl.create_default_context(
                    cafile=str(certfile)
                )
                if valid:
                    assert client.get(url).text == "valid TLS"
                else:
                    with pytest.raises(httpx.ConnectError):
                        client.get(url)
                    assert not client._transport.network.streams
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)
