import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import Request, Response

from app.api.routes import chat as chat_routes
from app.models import Chat, ChatEngine, ChatMessage, ChatVisibility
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
        trace_url="https://trace.example.test/1",
    )
    monkeypatch.setattr(chat_routes.chat_repo, "must_get", lambda *_: chat)
    monkeypatch.setattr(chat_routes.chat_repo, "get_messages", lambda *_: [msg])
    request = Request({"type": "http"})
    request.state.browser_id = None
    history = chat_routes.get_chat(request, Response(), None, None, chat.id)[
        "messages"
    ][0]
    assert bool(history.sources) is visible
    assert bool(history.trace_url) is visible

    flow = object.__new__(chat_flow.ChatFlow)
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
