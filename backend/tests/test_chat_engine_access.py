from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from llama_index.core.base.llms.types import ChatMessage

from app.models import ChatVisibility
from app.rag.chat import chat_flow, chat_service, config
from app.rag.chat.config import ChatEngineConfig


def engine(public=True):
    return SimpleNamespace(
        id=1,
        name="fixture",
        is_public=public,
        deleted_at=None,
        engine_options={},
        llm=None,
        fast_llm=None,
        reranker=None,
    )


def account(staff=False):
    return SimpleNamespace(
        id=uuid4(), is_verified=True, is_active=True, is_superuser=staff
    )


@pytest.mark.parametrize("name", ["", "default", "fixture"])
def test_public_resolution_checks_named_and_default_engines(monkeypatch, name):
    selected = engine()
    monkeypatch.setattr(
        config.chat_engine_repo,
        "get_default_engine",
        lambda _, *, need_public: selected,
    )
    monkeypatch.setattr(
        config.chat_engine_repo,
        "get_engine_by_name",
        lambda _, name, *, need_public: selected,
    )
    assert (
        ChatEngineConfig.load_from_db(None, name, need_public=True).get_db_chat_engine()
        is selected
    )
    selected.is_public = False
    with pytest.raises(HTTPException) as exc:
        ChatEngineConfig.load_from_db(None, name, need_public=True)
    assert exc.value.status_code == 404


def test_unknown_engine_names_stay_out_of_diagnostics(monkeypatch, caplog):
    monkeypatch.setattr(
        config.chat_engine_repo, "get_engine_by_name", lambda *args, **kwargs: None
    )
    fallback = Mock()
    monkeypatch.setattr(config.chat_engine_repo, "get_default_engine", fallback)
    for name in ("missing-first", "missing-second"):
        with pytest.raises(HTTPException) as exc:
            ChatEngineConfig.load_from_db(None, name, need_public=True)
        assert exc.value.status_code == 404
        assert name not in caplog.text
    fallback.assert_not_called()


def test_named_and_default_lookups_apply_visibility_in_the_database():
    from sqlmodel import Session, create_engine
    from app.models.chat_engine import ChatEngine

    database = create_engine("sqlite://")
    ChatEngine.__table__.create(database)
    with Session(database) as session:
        public = ChatEngine(name="published", is_public=True, engine_options={})
        private = ChatEngine(name="internal", is_default=True, engine_options={})
        session.add_all([public, private])
        session.commit()
        repo = config.chat_engine_repo
        assert repo.get_engine_by_name(session, "published", need_public=True) is public
        for name in ("internal", "absent"):
            assert repo.get_engine_by_name(session, name, need_public=True) is None
        assert repo.get_default_engine(session, need_public=True) is None
        assert repo.get_default_engine(session) is private
        assert repo.get_engine_by_name(session, "internal") is private


@pytest.mark.parametrize("new", [True, False])
@pytest.mark.parametrize(
    "visitor,staff_job,allowed",
    [
        (None, False, False),
        (account(), False, False),
        (account(True), False, True),
        (None, True, True),
    ],
)
def test_execution_authorizes_before_history_or_creation(
    monkeypatch, new, visitor, staff_job, allowed
):
    selected = engine(False)
    # The internal worker starts new evaluations. It carries no guest cookie.
    allowed = allowed and (new or not staff_job)
    monkeypatch.setattr(
        config.chat_engine_repo,
        "get_engine_by_name",
        lambda _, name, *, need_public: selected,
    )
    monkeypatch.setattr(
        chat_flow.chat_repo,
        "get",
        lambda *_: SimpleNamespace(
            engine=selected,
            deleted_at=None,
            user_id=visitor.id if visitor else None,
            browser_id=None,
        ),
    )

    class ReachedConversation(Exception):
        pass

    admitted = Mock()
    conversation = Mock(side_effect=ReachedConversation)
    monkeypatch.setattr(chat_flow.chat_repo, "get_context_messages", conversation)
    monkeypatch.setattr(chat_flow.chat_repo, "create_with_history", conversation)
    conversation_id = None if new else uuid4()
    with pytest.raises(ReachedConversation if allowed else HTTPException) as exc:
        chat_flow.ChatFlow(
            db_session=None,
            user=visitor,
            browser_id="fixture",
            origin="fixture",
            chat_messages=[ChatMessage(role="user", content="Hello")],
            engine_name=selected.name,
            chat_id=conversation_id,
            trusted_evaluation=staff_job,
            on_authorized=admitted,
        )
    assert conversation.called == allowed
    assert admitted.call_count == int(allowed)
    if allowed:
        admitted.assert_called_once_with(
            conversation.call_args.args[1].id if new else conversation_id
        )
    else:
        assert exc.value.status_code == 404


def test_retired_engine_never_falls_back_on_continuation(monkeypatch):
    original = engine()
    original.deleted_at = "2025-01-01"
    monkeypatch.setattr(
        chat_flow.chat_repo,
        "get",
        lambda *_: SimpleNamespace(
            engine=original, deleted_at=None, user_id=None, browser_id=None
        ),
    )
    fallback = Mock()
    monkeypatch.setattr(ChatEngineConfig, "load_from_db", fallback)
    with pytest.raises(HTTPException) as exc:
        chat_flow.ChatFlow(
            db_session=None,
            user=account(True),
            browser_id="fixture",
            origin="fixture",
            chat_messages=[ChatMessage(role="user", content="Continue")],
            engine_name="default",
            chat_id=uuid4(),
        )
    assert exc.value.status_code == 404
    fallback.assert_not_called()


def test_public_share_tracks_live_engine_visibility():
    selected = engine()
    owner = account()
    chat = SimpleNamespace(
        engine=selected,
        deleted_at=None,
        visibility=ChatVisibility.PUBLIC,
        user_id=owner.id,
    )
    assert chat_service.user_can_view_chat(chat, None)
    selected.is_public = False
    assert not chat_service.user_can_view_chat(chat, None)
    assert not chat_service.user_can_view_chat(chat, owner)
    assert chat_service.user_can_view_chat(chat, account(True))


@pytest.mark.parametrize("browser", ["browser", "h2.fixture"])
def test_chat_list_returns_only_visible_conversations(monkeypatch, browser):
    from importlib import import_module
    from sqlmodel import Session, create_engine
    from app.models import Chat, ChatFilters
    from app.repositories import chat_repo

    db = create_engine("sqlite://")
    visitor = account()
    ids = [uuid4() for _ in range(5)]
    with db.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE chat_engines(id integer, deleted_at text, is_public integer)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE chats(id text, user_id text, engine_id integer, browser_id text, visibility integer, deleted_at text, created_at text)"
        )
        conn.exec_driver_sql(
            "INSERT INTO chat_engines VALUES (1, NULL, 1), (2, NULL, 0)"
        )
        conn.exec_driver_sql(
            "INSERT INTO chats VALUES (?, ?, ?, ?, ?, NULL, NULL)",
            [
                (ids[0].hex, visitor.id.hex, 1, browser, 0),
                (ids[1].hex, None, 1, browser, 1),
                (ids[2].hex, visitor.id.hex, 2, browser, 0),
                (ids[3].hex, uuid4().hex, 1, browser, 0),
                (ids[4].hex, None, 1, browser, 0),
                (uuid4().hex, None, 1, None, 1),
            ],
        )

    def visible_ids(session, query, params):
        return set(session.execute(query.with_only_columns(Chat.id)).scalars())

    monkeypatch.setattr(import_module("app.repositories.chat"), "paginate", visible_ids)
    with Session(db) as session:
        guest_ids = {ids[1], ids[4]} if browser == "h2.fixture" else set()
        assert chat_repo.paginate(session, visitor, browser, ChatFilters()) == {ids[0]}
        assert chat_repo.paginate(session, None, browser, ChatFilters()) == guest_ids
        assert chat_repo.paginate(session, None, None, ChatFilters()) == set()
    db.dispose()
