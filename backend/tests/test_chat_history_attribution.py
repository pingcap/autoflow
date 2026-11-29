from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlmodel import Session, SQLModel, create_engine

from app.api.routes.chat import ChatRequest
from app.models import (
    Chat,
    ChatEngine,
    ChatMessage,
    ChatVisibility,
    LLM,
    RerankerModel,
    User,
)
from app.rag.chat import chat_flow
from app.rag.chat.config import ChatEngineConfig
from app.repositories import chat_repo


@pytest.mark.parametrize("with_context", [False, True])
def test_new_and_continued_chat_attribute_messages_to_their_source(
    with_context, monkeypatch
):
    db = create_engine("sqlite://")
    tables = [User, LLM, RerankerModel, ChatEngine, Chat, ChatMessage]
    SQLModel.metadata.create_all(db, tables=[model.__table__ for model in tables])
    monkeypatch.setattr(
        chat_flow,
        "SiteSetting",
        SimpleNamespace(
            langfuse_secret_key=None, langfuse_public_key=None, langfuse_host=None
        ),
    )
    monkeypatch.setattr(chat_flow, "LlamaIndexInstrumentor", Mock())
    monkeypatch.setattr(
        chat_flow, "LangfuseContextManager", lambda _: SimpleNamespace(trace_url=None)
    )
    monkeypatch.setattr(ChatEngineConfig, "get_llama_llm", Mock())
    monkeypatch.setattr(ChatEngineConfig, "get_fast_llama_llm", Mock())
    monkeypatch.setattr(ChatEngineConfig, "get_knowledge_bases", lambda *_: [])
    monkeypatch.setattr(chat_flow, "get_dspy_lm_by_llama_llm", Mock())
    monkeypatch.setattr(chat_flow, "RetrieveFlow", Mock())

    context = (
        [
            {"role": "user", "content": "When does the meeting start?"},
            {"role": "assistant", "content": "The agenda lists ten o'clock."},
        ]
        if with_context
        else []
    )
    first = ChatRequest(
        messages=[*context, {"role": "user", "content": "Summarize the agenda."}]
    )
    expected_context = [("user", message["content"]) for message in context]
    browser = "h2.local-test-session"

    with Session(db, expire_on_commit=False) as session:
        session.add(ChatEngine(name="fixture", is_default=True, is_public=True))
        session.commit()
        flow = chat_flow.ChatFlow(
            db_session=session,
            user=None,
            browser_id=browser,
            origin=None,
            chat_messages=first.messages,
        )
        assert [(m.role, m.content) for m in flow.chat_history] == expected_context
        started = next(flow._chat_start()).payload
        list(
            flow._chat_finish(
                started.assistant_message, started.user_message, "Agenda summary."
            )
        )
        chat_id = flow.db_chat_obj.id

    with Session(db) as session:
        chat = chat_repo.must_get(session, chat_id)
        assert chat.visibility == ChatVisibility.PRIVATE
        stored = chat_repo.get_messages(session, chat)
        transcript = expected_context + [
            ("user", "Summarize the agenda."),
            ("assistant", "Agenda summary."),
        ]
        assert [(m.role, m.content) for m in stored] == transcript
        assert [m.meta.get("source") for m in stored] == ["client_history"] * len(
            context
        ) + [None, None]
        followup = ChatRequest(
            messages=[
                {"role": "user", "content": "A local note."},
                {"role": "user", "content": "What comes next?"},
            ]
        )
        continued = chat_flow.ChatFlow(
            db_session=session,
            user=None,
            browser_id=browser,
            origin=None,
            chat_id=chat_id,
            chat_messages=followup.messages,
        )
        assert [(m.role, m.content) for m in continued.chat_history] == transcript
        assert continued.user_question == "What comes next?"
    db.dispose()
