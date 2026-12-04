import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient

from app.api.routes import chat as chat_routes
from app.auth.users import optional_current_user
from app.core.db import get_db_session
from sqlalchemy import text
from sqlmodel import Session, create_engine

from app.models import Chat, ChatEngine, ChatMessage, ChatVisibility, User
from app.rag.chat import chat_flow
from app.rag.chat.chat_service import get_final_chat_result
from app.rag.chat.retrieve.retrieve_flow import SourceDocument
from app.rag.chat.stream_protocol import ChatEvent, ChatStreamDataPayload
from app.rag.types import ChatEventType, ChatMessageSate


@pytest.mark.parametrize(
    "saved,current,visible",
    [
        ({}, {}, True),
        ({"hide_sources": True}, {}, False),
        ({}, {"hide_sources": True}, False),
        ('{"hide_sources":true}', {}, False),
        ("invalid", {}, False),
    ],
)
def test_citations_follow_saved_and_current_visibility(
    saved, current, visible, monkeypatch
):
    chat = Chat(id=uuid4(), engine_options=saved, visibility=ChatVisibility.PUBLIC)
    chat.engine = ChatEngine(id=1, is_public=True, engine_options=current)
    citation = SourceDocument(id=1, name="Example document", source_uri="example.txt")
    msg = ChatMessage(
        id=1,
        role="assistant",
        content="Answer",
        chat_id=chat.id,
        sources=[citation.model_dump()],
        graph_data={"knowledge_base_ids": [3], "query": "Saved question"},
        meta={
            "task_id": "fixture",
            "goal": "Index notes",
            "future_field": {"source": "notes"},
        },
        trace_url="https://trace.example.test/1",
    )
    monkeypatch.setattr(chat_routes.chat_repo, "must_get", lambda *_: chat)
    monkeypatch.setattr(chat_routes.chat_repo, "get_messages", lambda *_: [msg])
    app = FastAPI()
    app.include_router(chat_routes.router)
    app.dependency_overrides[get_db_session] = lambda: None
    app.dependency_overrides[optional_current_user] = lambda: None

    @app.middleware("http")
    async def browser(request, call_next):
        request.state.browser_id = None
        return await call_next(request)

    with TestClient(app) as client:
        response = client.get(f"/chats/{chat.id}")
        assert response.status_code == 200, response.text
        history = response.json()["messages"][0]
    assert bool(history["sources"]) is visible
    assert bool(history["trace_url"]) is visible
    assert history["graph_data"] == {}
    assert history["meta"] == (msg.meta if visible else {})

    flow = object.__new__(chat_flow.ChatFlow)
    flow.api_key_id = None
    flow.db_chat_obj = chat
    flow.engine_config = SimpleNamespace(
        llm=SimpleNamespace(text_qa_prompt="Example"),
        hide_sources=current.get("hide_sources", False),
    )
    flow._trace_manager = SimpleNamespace(span=lambda **_: nullcontext(Mock()))
    flow._llm = Mock()
    flow.user_question = "Example?"
    flow.retrieve_flow = Mock()
    flow.retrieve_flow.get_source_documents_from_nodes.return_value = [citation]
    provider = Mock()
    provider.synthesize.return_value = SimpleNamespace(
        response_gen=["Answer"], source_nodes=[]
    )
    monkeypatch.setattr(chat_flow, "get_response_synthesizer", lambda **_: provider)
    events = list(flow._generate_answer(flow.user_question, "", []))
    annotation = next(
        event
        for event in events
        if getattr(event.payload, "state", None) == ChatMessageSate.SOURCE_NODES
    )
    assert ("example.txt" in json.dumps(annotation.payload.dump())) is visible

    chunk = ChatStreamDataPayload(chat, msg, msg)
    assert bool(chunk.dump()[0]["assistant_message"]["sources"]) is visible
    for role in ("user_message", "assistant_message"):
        wire = chunk.dump()[0][role]
        assert wire["graph_data"] == {}
        assert wire["meta"] == (msg.meta if visible else {})
    result = get_final_chat_result(
        iter([*events, ChatEvent(ChatEventType.DATA_PART, chunk)])
    )
    assert bool(result.sources) is visible
    assert bool(result.trace) is visible
    assert result.content == "Answer"
    if visible:
        hidden_engine_chunk = ChatStreamDataPayload(chat, msg, msg, hide_sources=True)
        assert hidden_engine_chunk.assistant_message.sources == []
    assert msg.sources == [citation.model_dump()]
    assert msg.trace_url == "https://trace.example.test/1"
    assert msg.graph_data["knowledge_base_ids"] == [3]
    assert msg.meta["future_field"] == {"source": "notes"}


@pytest.mark.parametrize(
    "role,global_enabled,public_enabled,hidden,expected",
    [
        ("guest", True, True, None, False),
        ("member", True, True, None, False),
        ("inactive-admin", True, True, None, False),
        ("unverified-admin", True, True, None, False),
        ("admin", True, True, None, True),
        ("admin", False, True, None, False),
        ("admin", True, False, None, False),
        ("admin", True, True, "saved", False),
        ("admin", True, True, "current", False),
        ("admin", None, None, None, False),
    ],
)
def test_stored_verification_link_requires_admin_and_enabled_policy(
    role, global_enabled, public_enabled, hidden, expected, monkeypatch
):
    user = (
        None
        if role == "guest"
        else User(
            id=uuid4(),
            is_superuser=role != "member",
            is_active=role != "inactive-admin",
            is_verified=role != "unverified-admin",
        )
    )
    chat = Chat(
        id=uuid4(),
        engine_options={"hide_sources": hidden == "saved"},
        visibility=ChatVisibility.PUBLIC,
    )
    chat.engine = ChatEngine(
        is_public=True, engine_options={"hide_sources": hidden == "current"}
    )
    link = "https://verifier.example.test/jobs/example"
    msg = ChatMessage(
        id=2,
        role="assistant",
        content="An answer",
        chat_id=chat.id,
        post_verification_result_url=link,
    )
    question = ChatMessage(id=1, role="user", content="A question", chat_id=chat.id)
    monkeypatch.setattr(chat_routes.chat_repo, "must_get", lambda *_: chat)
    monkeypatch.setattr(
        chat_routes.chat_repo, "get_messages", lambda *_: [question, msg]
    )
    request = Request({"type": "http"})
    request.state.browser_id = None

    engine = create_engine("sqlite://")
    try:
        if global_enabled is not None:
            with engine.begin() as conn:
                conn.exec_driver_sql(
                    "CREATE TABLE site_settings (name TEXT, value JSON)"
                )
                conn.execute(
                    text("INSERT INTO site_settings VALUES (:name, :value)"),
                    [
                        {
                            "name": "enable_post_verifications",
                            "value": json.dumps(global_enabled),
                        },
                        {
                            "name": "enable_post_verifications_for_widgets",
                            "value": json.dumps(public_enabled),
                        },
                    ],
                )
        with Session(engine) as session:
            history = chat_routes.get_chat(request, Response(), session, user, chat.id)
            flow = object.__new__(chat_flow.ChatFlow)
            flow.api_key_id = None
            flow.user, flow.db_session, flow.db_chat_obj = user, session, chat
            flow.engine_config = SimpleNamespace(hide_sources=hidden == "current")
            streamed = flow._message_event(question, msg).payload.dump()[0][
                "assistant_message"
            ]
            for record in [history["messages"][1].model_dump(), streamed]:
                assert record["content"] == "An answer"
                assert record["post_verification_result_url"] == (
                    link if expected else None
                )
            flow.api_key_id = 1
            keyed = flow._message_event(question, msg).payload.dump()[0]
            assert keyed["assistant_message"]["post_verification_result_url"] is None
            assert msg.post_verification_result_url == link
    finally:
        engine.dispose()
