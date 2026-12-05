from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.api.routes import chat as chat_routes
from app.auth.browser_session import identify_browser
from app.auth.chat_access import can_continue_chat
from app.auth.users import optional_current_user
from app.core.config import settings
from app.core.db import get_db_session
from app.models import Chat, ChatEngine, ChatVisibility


def make_app(monkeypatch, visibility=ChatVisibility.PUBLIC):
    app = FastAPI()
    app.middleware("http")(identify_browser)
    app.include_router(chat_routes.router)
    app.dependency_overrides[get_db_session] = lambda: None
    app.dependency_overrides[optional_current_user] = lambda: None
    saved = {}

    @app.post("/fixture")
    def create(request: Request):
        chat = Chat(
            id=uuid4(),
            title="Example",
            visibility=visibility,
            browser_id=request.state.browser_id,
            user_id=None,
        )
        chat.engine = ChatEngine(name="Fixture", is_public=True)
        saved["chat"] = chat
        return {"id": chat.id}

    monkeypatch.setattr(chat_routes.chat_repo, "must_get", lambda *_: saved["chat"])
    monkeypatch.setattr(chat_routes.chat_repo, "get_messages", lambda *_: [])
    return app, saved


def test_private_guest_chat_follows_its_browser_session(monkeypatch):
    app, _ = make_app(monkeypatch, ChatVisibility.PRIVATE)
    with (
        TestClient(app, base_url="https://testserver") as owner,
        TestClient(app, base_url="https://testserver") as reader,
    ):
        path = "/chats/" + owner.post("/fixture").json()["id"]
        detail = owner.get(path)
        assert detail.status_code == 200
        assert detail.json()["can_continue"] is True
        assert detail.headers["cache-control"] == "private, no-store"
        assert reader.get(path).status_code == 403


def test_guest_can_resume_from_same_browser_and_share_read_access(monkeypatch):
    app, saved = make_app(monkeypatch)
    with (
        TestClient(app, base_url="https://testserver") as owner,
        TestClient(app, base_url="https://testserver") as reader,
    ):
        first = owner.post("/fixture")
        assert first.status_code == 200
        assert {"httponly", "secure", "samesite=lax"} <= {
            a.strip().lower() for a in first.headers["set-cookie"].split(";")
        }
        path = f"/chats/{first.json()['id']}"
        original = owner.get(path)
        shared = reader.get(path)
        assert original.json()["can_continue"] is True
        assert shared.json()["can_continue"] is False
        assert original.json()["chat"]["browser_id"] is None
        assert original.headers["cache-control"] == "private, no-store"
        assert saved["chat"].browser_id.startswith("h2.")
        assert len(saved["chat"].browser_id) <= 50
        assert (
            owner.cookies.get(settings.BROWSER_ID_COOKIE_NAME)
            != saved["chat"].browser_id
        )


def test_legacy_guest_links_remain_readable_after_cookie_replacement(monkeypatch):
    app, saved = make_app(monkeypatch)
    with TestClient(app, base_url="https://testserver") as client:
        response = client.post("/fixture")
        chat = saved["chat"]
        legacy_id = str(uuid4())
        chat.browser_id = legacy_id
        # A visitor with a pre-upgrade cookie receives a fresh browser session.
        client.cookies.clear()
        client.cookies.set(
            settings.BROWSER_ID_COOKIE_NAME,
            legacy_id,
            domain="testserver.local",
            path="/",
        )
        shared = client.get(f"/chats/{response.json()['id']}")
        assert shared.status_code == 200
        assert "set-cookie" in shared.headers
        assert shared.json()["can_continue"] is False
        assert shared.json()["chat"]["browser_id"] is None


def test_account_chat_continuation_uses_the_account():
    owner = SimpleNamespace(
        id=uuid4(), is_active=True, is_verified=True, is_superuser=False
    )
    other = SimpleNamespace(
        id=uuid4(), is_active=True, is_verified=True, is_superuser=False
    )
    chat = SimpleNamespace(user_id=owner.id, deleted_at=None, browser_id=None)
    assert can_continue_chat(chat, owner, None)
    assert not can_continue_chat(chat, other, None)
    assert not can_continue_chat(chat, None, None)
    guest_chat = SimpleNamespace(user_id=None, deleted_at=None, browser_id="h2.fixture")
    assert can_continue_chat(guest_chat, None, "h2.fixture")
    assert not can_continue_chat(guest_chat, owner, "h2.fixture")


def test_v2_bearer_migration_has_one_expiry_across_restarts(monkeypatch):
    import base64
    import hashlib
    import secrets
    from app.auth import browser_session

    now = 1_000_000
    legacy = "v2." + secrets.token_urlsafe(32)
    stored = (
        "h2."
        + base64.urlsafe_b64encode(hashlib.sha256(legacy.encode()).digest())
        .rstrip(b"=")
        .decode()
    )
    monkeypatch.setattr(browser_session, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr(settings, "BROWSER_ID_COOKIE_MAX_AGE", 300)
    monkeypatch.setattr(settings, "BROWSER_V2_MIGRATION_STARTED_AT", now - 200)
    app, saved = make_app(monkeypatch)
    with TestClient(app, base_url="https://testserver") as client:

        def send_legacy():
            client.cookies.clear()
            client.cookies.set(
                settings.BROWSER_ID_COOKIE_NAME,
                legacy,
                domain="testserver.local",
                path="/",
            )
            return client.post("/fixture")

        migrated = send_legacy()
        assert saved["chat"].browser_id == stored
        assert "max-age=100" in migrated.headers["set-cookie"].lower()
        signed = client.cookies.get(settings.BROWSER_ID_COOKIE_NAME)
        secret = settings.SECRET_KEY.get_secret_value()
        assert (
            browser_session.verify_browser_session(signed, secret, 300, now + 99)
            == stored
        )
        assert (
            browser_session.verify_browser_session(signed, secret, 300, now + 100)
            is None
        )
        now += 100
        send_legacy()
        assert saved["chat"].browser_id != stored
        monkeypatch.setattr(settings, "BROWSER_V2_MIGRATION_STARTED_AT", None)
        send_legacy()
        assert saved["chat"].browser_id != stored
