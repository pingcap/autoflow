from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import event
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastapi_pagination import add_pagination
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from app.api.admin_routes import chat_engine as admin
from app.api.routes import chat_engine as public
from app.auth.users import current_superuser
from app.core.db import get_db_session
from app.core.config import settings
from app.models import ChatEngine, ChatEngineUpdate, StaffActionLog
from app.rag.chat.config import ChatEngineConfig
from app.repositories import chat_engine_repo
from app.security.verification_credentials import SEALED_TOKEN, TOKEN, URL


@pytest.fixture
def database():
    db = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    ChatEngine.__table__.create(db)
    StaffActionLog.__table__.create(db)
    yield db
    db.dispose()


def test_saved_verification_token_is_write_only_across_engine_routes(
    database, monkeypatch
):
    monkeypatch.setattr(
        settings, "VERIFICATION_ALLOWED_ORIGINS", ["https://verify.example.test"]
    )
    app = FastAPI()
    app.include_router(admin.router)
    app.include_router(public.router)
    add_pagination(app)
    actor = SimpleNamespace(id=uuid4())
    app.dependency_overrides[current_superuser] = lambda: actor

    def sessions():
        with Session(database) as session:
            yield session

    app.dependency_overrides[get_db_session] = sessions
    url_key, token_key = "post_verification_url", "post_verification_token"
    flag = "post_verification_token_configured"
    url = "https://verify.example.test/one"
    new_url = "https://verify.example.test/two"
    old, new = uuid4().hex, uuid4().hex
    with TestClient(app) as client:

        def checked(response, status=200):
            assert response.status_code == status
            assert all(value not in response.text for value in (old, new))
            assert SEALED_TOKEN not in response.text
            assert response.headers["cache-control"] == "private, no-store"
            return response.json()

        def runtime():
            with Session(database) as session:
                engine = chat_engine_repo.must_get(session, ident)
                assert (
                    flag not in engine.engine_options
                    and TOKEN not in engine.engine_options
                )
                assert all(
                    value not in str(engine.engine_options) for value in (old, new)
                )
                return ChatEngineConfig.from_engine(engine, need_public=False)

        item = checked(
            client.post(
                "/admin/chat-engines",
                json={
                    "name": "Test verifier",
                    "is_public": True,
                    "engine_options": {
                        url_key: url,
                        token_key: old,
                        "hide_sources": True,
                    },
                },
            )
        )
        ident = item["id"]
        detail = f"/admin/chat-engines/{ident}"
        options = detail + "/options"
        for value in (
            item,
            checked(client.get(detail)),
            checked(client.get("/admin/chat-engines"))["items"][0],
        ):
            assert token_key not in value["engine_options"]
            assert value["engine_options"][flag] is True
        assert token_key not in checked(
            client.get("/admin/chat-engines-default-config")
        )
        for path in ("/chat-engines", f"/chat-engines/{ident}"):
            response = client.get(path)
            assert (
                response.status_code == 200
                and old not in response.text
                and flag not in response.text
            )

        # Old clients can round-trip the returned options without overwriting the saved key.
        checked(client.put(detail, json={"engine_options": item["engine_options"]}))
        checked(client.patch(options, json={"options": {"hide_sources": False}}))
        assert runtime().post_verification_token == old and not runtime().hide_sources
        for update in ({url_key: new_url}, {url_key: new_url, token_key: old}):
            response = client.put(detail, json={"engine_options": update})
            assert response.status_code == 409 and old not in response.text
        checked(
            client.patch(
                options,
                json={
                    "options": {url_key: new_url, token_key: new},
                    "expected_verification_url": url,
                },
            )
        )
        assert (
            runtime().post_verification_url == new_url
            and runtime().post_verification_token == new
        )
        stale = client.patch(
            options, json={"options": {token_key: ""}, "expected_verification_url": url}
        )
        assert stale.status_code == 409 and runtime().post_verification_token == new
        cleared = checked(
            client.patch(
                options,
                json={"options": {token_key: ""}, "expected_verification_url": new_url},
            )
        )
        assert (
            cleared["engine_options"][flag] is False
            and runtime().post_verification_token is None
        )
        checked(
            client.put(detail, json={"engine_options": {url_key: url, token_key: old}})
        )
        assert checked(client.delete(detail))["engine_options"][flag] is True
        with Session(database) as session:
            audit = session.exec(
                select(StaffActionLog).where(StaffActionLog.target_id == ident)
            ).all()
            assert audit and all(
                value not in str([(r.before, r.after) for r in audit])
                for value in (old, new)
            )


def test_stale_engine_update_uses_latest_stored_verification_token(
    database, monkeypatch
):
    monkeypatch.setattr(
        settings, "VERIFICATION_ALLOWED_ORIGINS", ["https://verify.example.test"]
    )
    old, replacement = uuid4().hex, uuid4().hex
    with Session(database) as first, Session(database) as second:
        engine = chat_engine_repo.create(
            first,
            ChatEngine(
                name="Legacy",
                engine_options={
                    "post_verification_url": "https://verify.example.test",
                    "post_verification_token": old,
                },
            ),
        )
        other = chat_engine_repo.must_get(second, engine.id)
        chat_engine_repo.update(
            second,
            other,
            ChatEngineUpdate(engine_options={"post_verification_token": replacement}),
        )
        chat_engine_repo.update(
            first, engine, ChatEngineUpdate(engine_options={"hide_sources": True})
        )
        assert TOKEN not in engine.engine_options
        assert (
            ChatEngineConfig.from_engine(
                engine, need_public=False
            ).post_verification_token
            == replacement
        )
        assert (
            engine.engine_options["post_verification_url"]
            == "https://verify.example.test"
        )


def test_tokens_never_enter_engine_write_parameters_and_corrupt_tokens_can_be_removed(
    database, monkeypatch
):
    url = "https://verify.example.test"
    monkeypatch.setattr(settings, "VERIFICATION_ALLOWED_ORIGINS", [url])
    token = uuid4().hex

    def inspect_sql(connection, cursor, statement, parameters, context, executemany):
        assert token not in str(parameters)

    event.listen(database, "before_cursor_execute", inspect_sql)
    try:
        with Session(database) as db:
            engine = chat_engine_repo.create(
                db,
                ChatEngine(
                    name="Fixture",
                    engine_options={
                        "post_verification_url": url,
                        TOKEN: token,
                    },
                ),
            )
            original = engine.engine_options[SEALED_TOKEN]
            chat_engine_repo.update(
                db, engine, ChatEngineUpdate(engine_options={"hide_sources": True})
            )
            assert engine.engine_options[SEALED_TOKEN] == original
            engine.engine_options = {
                **engine.engine_options,
                SEALED_TOKEN: "unreadable",
            }
            db.commit()
            chat_engine_repo.update(
                db, engine, ChatEngineUpdate(engine_options={TOKEN: ""})
            )
            assert (
                TOKEN not in engine.engine_options
                and SEALED_TOKEN not in engine.engine_options
            )
            assert engine.engine_options["post_verification_url"] == url
    finally:
        event.remove(database, "before_cursor_execute", inspect_sql)


def test_revoking_verifier_origin_disables_only_verification(monkeypatch):
    url = "https://verify.example.test/jobs"
    engine = ChatEngine(
        id=7,
        name="sample",
        is_public=True,
        engine_options={"post_verification_url": url, "hide_sources": True},
    )
    monkeypatch.setattr(settings, "VERIFICATION_ALLOWED_ORIGINS", [])
    config = ChatEngineConfig.from_engine(engine, need_public=True)
    assert config.hide_sources and config.post_verification_url is None
    assert engine.engine_options["post_verification_url"] == url
    monkeypatch.setattr(
        settings, "VERIFICATION_ALLOWED_ORIGINS", ["https://verify.example.test"]
    )
    assert (
        ChatEngineConfig.from_engine(engine, need_public=True).post_verification_url
        == url
    )


def test_unmigrated_token_stays_disabled_during_an_unrelated_options_edit(database):
    from fastapi import HTTPException

    with Session(database) as db:
        original = {
            URL: "https://verify.example.test",
            TOKEN: "legacy-fixture",
            "hide_sources": False,
        }
        engine = ChatEngine(name="Legacy", engine_options=original)
        db.add(engine)
        db.commit()
        with pytest.raises(HTTPException) as failure:
            chat_engine_repo.update(
                db, engine, ChatEngineUpdate(engine_options={"hide_sources": True})
            )
        assert failure.value.status_code == 409
        db.rollback()
        assert engine.engine_options == original
        assert (
            ChatEngineConfig.from_engine(
                engine, need_public=False
            ).post_verification_token
            is None
        )


def test_encoded_legacy_options_keep_other_settings_when_the_token_is_removed(
    database, monkeypatch
):
    monkeypatch.setattr(
        settings, "VERIFICATION_ALLOWED_ORIGINS", ["https://verify.example.test"]
    )
    import json
    from app.models.chat_engine import ChatEngineOptionsPatch

    with Session(database) as db:
        url = "https://verify.example.test"
        engine = ChatEngine(
            name="Encoded",
            engine_options=json.dumps(
                {URL: url, TOKEN: "fixture", "hide_sources": True}
            ),
        )
        db.add(engine)
        db.commit()
        assert admin.admin_engine(engine).engine_options == {
            URL: url,
            "post_verification_token_configured": True,
            "hide_sources": True,
        }
        patch = ChatEngineOptionsPatch(
            options={TOKEN: ""}, expected_verification_url=url
        )
        updated = chat_engine_repo.update(
            db,
            engine,
            ChatEngineUpdate(engine_options=patch.options),
            options_patch=patch,
        )
        assert (
            updated.engine_options[URL] == url
            and updated.engine_options["hide_sources"]
        )
        assert (
            TOKEN not in updated.engine_options
            and SEALED_TOKEN not in updated.engine_options
        )


def test_dispatch_reads_rotated_credentials_and_requires_the_original_destination(
    tmp_path,
):
    from app.security.verification_credentials import seal_options

    database = create_engine(f"sqlite:///{tmp_path / 'verification.db'}")
    ChatEngine.__table__.create(database)
    url = "https://verify.example.test/jobs"
    with Session(database) as writer:
        row = ChatEngine(name="Checks", engine_options={URL: url})
        writer.add(row)
        writer.commit()
        ident = row.id
        with Session(database) as chat:
            chat.get(ChatEngine, ident)

            def save(options):
                row.engine_options = seal_options(ident, options)
                writer.add(row)
                writer.commit()

            def destination():
                return chat_engine_repo.verification_destination(
                    chat, ident, url, had_token=True
                )

            save({URL: url, TOKEN: "first-fixture"})
            assert destination() == (url, "first-fixture")
            save({URL: url, TOKEN: "second-fixture"})
            assert destination() == (url, "second-fixture")
            save({URL: url})
            assert destination() is None
            assert chat_engine_repo.verification_destination(
                chat, ident, url, had_token=False
            ) == (url, None)
            save({URL: url + "/other", TOKEN: "third-fixture"})
            assert destination() is None
    database.dispose()
