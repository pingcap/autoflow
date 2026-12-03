import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import Response
from fastapi_pagination import Page, Params

from app.api.routes import chat as chats
from app.api.routes import chat_engine as engines
from app.models import Chat, ChatEngine, ChatMessage, ChatVisibility
from app.rag.chat.config import ChatEngineConfig
from app.rag.chat.public_options import public_engine_options
from app.rag.chat.stream_protocol import ChatStreamDataPayload


@pytest.fixture
def configured_options():
    return {
        "hide_sources": True,
        "further_questions": True,
        "knowledge_base": {
            "linked_knowledge_base": {"id": 2, "operator_note": "sample note"},
            "linked_knowledge_bases": [{"id": 3, "operator_note": "sample note"}],
        },
        "knowledge_graph": {
            "enabled": True,
            "metadata_filter": {"enabled": True, "filters": {"group": "sample group"}},
        },
        "vector_search": {
            "top_k": 4,
            "reranker": {"top_n": 3, "operator_note": "sample note"},
            "metadata_filter": {"enabled": True, "filters": {"group": "sample group"}},
        },
        "llm": {"text_qa_prompt": "operator-template"},
        "external_engine_config": {
            "stream_chat_api_url": "https://stream.example.test"
        },
        "post_verification_url": "https://verifier.example.test",
        "post_verification_token": "test-only-provider-credential",
    }


def assert_reader_options(options):
    assert options["is_external_engine"] is True
    assert options["hide_sources"] is True
    assert options["further_questions"] is True
    assert options["knowledge_graph"]["enabled"] is True
    assert options["knowledge_base"]["linked_knowledge_base"] == {"id": 2}
    assert options["knowledge_base"]["linked_knowledge_bases"] == [{"id": 3}]
    assert options["vector_search"]["top_k"] == 4
    assert options["vector_search"]["reranker"]["top_n"] == 3
    assert "metadata_filter" not in options["knowledge_graph"]
    assert "metadata_filter" not in options["vector_search"]
    assert "operator_note" not in options["vector_search"]["reranker"]
    assert options["llm"] == {}
    assert (
        not {
            "external_engine_config",
            "post_verification_url",
            "post_verification_token",
        }
        & options.keys()
    )


def test_current_engine_lists_and_details_use_copies(configured_options, monkeypatch):
    db_engine = ChatEngine(
        id=1, name="public", is_public=True, engine_options=configured_options
    )
    params = Params()
    page = Page[ChatEngine].create([db_engine], params=params, total=1)
    monkeypatch.setattr(engines.chat_engine_repo, "paginate", lambda *a, **k: page)
    monkeypatch.setattr(engines.chat_engine_repo, "must_get", lambda *a, **k: db_engine)
    assert_reader_options(engines.get_chat_engine(None, 1).engine_options)
    assert_reader_options(
        engines.list_chat_engines(None, params).items[0].engine_options
    )
    assert db_engine.engine_options == configured_options
    assert (
        ChatEngineConfig.model_validate(configured_options).is_external_engine is True
    )
    assert ChatEngineConfig().is_external_engine is False


@pytest.mark.parametrize("encode", [False, True])
def test_historical_snapshots_are_filtered_on_read_and_stream(
    configured_options, encode, monkeypatch
):
    raw = json.dumps(configured_options) if encode else configured_options
    db_engine = ChatEngine(
        id=1, name="public", is_public=True, engine_options=configured_options
    )
    obj = Chat(
        id=uuid4(),
        title="Example",
        engine_id=1,
        engine=db_engine,
        engine_options=raw,
        visibility=ChatVisibility.PUBLIC,
    )
    msg = ChatMessage(id=1, chat_id=obj.id, role="assistant", content="Example")
    params = Params()
    request = SimpleNamespace(state=SimpleNamespace(browser_id=None))
    monkeypatch.setattr(
        chats.chat_repo,
        "paginate",
        lambda *a: Page[Chat].create([obj], params=params, total=1),
    )
    monkeypatch.setattr(chats.chat_repo, "must_get", lambda *a: obj)
    monkeypatch.setattr(chats.chat_repo, "get_messages", lambda *a: [msg])
    monkeypatch.setattr(chats.chat_repo, "update", lambda *a: obj)
    monkeypatch.setattr(chats, "user_can_edit_chat", lambda *a: True)
    assert_reader_options(
        chats.list_chats(request, Response(), None, None, None, params)
        .items[0]
        .engine_options
    )
    assert_reader_options(
        chats.get_chat(request, Response(), None, None, obj.id)["chat"].engine_options
    )
    assert_reader_options(chats.update_chat(None, None, obj.id, None).engine_options)
    assert_reader_options(
        ChatStreamDataPayload(obj, msg, msg).dump()[0]["chat"]["engine_options"]
    )
    assert obj.engine_options == raw
    assert public_engine_options(public_engine_options(raw)) == public_engine_options(
        raw
    )


def test_unreadable_saved_options_have_private_defaults():
    assert public_engine_options("invalid-json") == {
        "hide_sources": True,
        "is_external_engine": False,
    }


def test_malformed_nested_snapshot_uses_private_defaults():
    options = {"knowledge_graph": {"depth": {"unexpected": "sample note"}}}
    assert public_engine_options(options) == {
        "hide_sources": True,
        "is_external_engine": False,
    }
