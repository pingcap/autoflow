import anyio
import pytest
from llama_index.core.base.llms.types import ChatMessage as SDKMessage
from pydantic import ValidationError
from sqlalchemy import event
from sqlmodel import Session, SQLModel, create_engine, select
from starlette.responses import Response

from app.api.routes.chat import ChatRequest
from app.models import Chat, ChatEngine, ChatMessage, LLM, RerankerModel, User
from app.repositories import chat_repo
from app.security.generation_body import GenerationBodyLimitMiddleware


def message(content):
    return {"role": "user", "content": content}


def test_text_history_limits_include_the_current_turn():
    assert len(ChatRequest(messages=[message("a" * 2000)] * 20).messages) == 20
    for messages in (
        [],
        [message("a")] * 21,
        [message("a" * 20_001)],
        [message("a" * 20_000)] * 2 + [message("b")],
        [message("😀" * 16_384)],
        [{"role": "assistant", "content": "A quoted reply."}],
    ):
        with pytest.raises(ValidationError):
            ChatRequest(messages=messages)


def test_sdk_and_plain_text_messages_have_the_same_content():
    sdk_message = SDKMessage(content="A meeting agenda.").model_dump(mode="json")
    plain = ChatRequest(messages=[{"content": "A meeting agenda."}])
    assert ChatRequest(messages=[sdk_message]) == plain


@pytest.mark.parametrize("accept", [True, False])
def test_chunked_chat_body_on_a_mounted_application(accept):
    chunks = iter([b"Good ", b"morning"])
    received = []
    statuses = []

    async def receive():
        chunk = next(chunks)
        return {"type": "http.request", "body": chunk, "more_body": chunk == b"Good "}

    async def send(event):
        if event["type"] == "http.response.start":
            statuses.append(event["status"])

    async def endpoint(scope, receive, send):
        received.append((await receive())["body"])
        await Response(status_code=204)(scope, receive, send)

    app = GenerationBodyLimitMiddleware(endpoint, max_bytes=12 if accept else 10)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/site/api/v1/chats/",
        "root_path": "/site",
    }
    anyio.run(app, scope, receive, send)
    assert statuses == ([204] if accept else [413])
    assert received == ([b"Good morning"] if accept else [])


def test_chat_ingress_is_configured_in_both_entry_points():
    from app.api_server import app as server
    from main import app as cli

    for app in (server, cli):
        assert (
            sum(m.cls is GenerationBodyLimitMiddleware for m in app.user_middleware)
            == 1
        )


@pytest.mark.parametrize("interrupt", [True, False])
def test_initial_context_commits_together_and_can_be_retried(interrupt):
    db = create_engine("sqlite://")
    tables = [User, LLM, RerankerModel, ChatEngine, Chat, ChatMessage]
    SQLModel.metadata.create_all(db, tables=[m.__table__ for m in tables])
    notes = ["Meeting notes.", "Follow up on Friday."]
    commits = []
    with Session(db) as session:
        event.listen(session, "after_commit", lambda _: commits.append(True))

        def fail_history(session, flush_context, instances):
            if any(isinstance(row, ChatMessage) for row in session.new):
                raise RuntimeError("simulated database failure")

        if interrupt:
            event.listen(session, "before_flush", fail_history)
            with pytest.raises(RuntimeError, match="simulated database failure"):
                chat_repo.create_with_history(session, Chat(title="Agenda"), notes)
            assert commits == []
            with Session(db) as reader:
                assert reader.exec(select(Chat.id)).all() == []
                assert reader.exec(select(ChatMessage.id)).all() == []
            event.remove(session, "before_flush", fail_history)
        chat = chat_repo.create_with_history(session, Chat(title="Agenda"), notes)
        assert commits == [True]
        chat_id = chat.id
    with Session(db) as reader:
        assert reader.exec(select(Chat.id)).all() == [chat_id]
        stored = reader.exec(select(ChatMessage).order_by(ChatMessage.ordinal)).all()
        assert [(row.ordinal, row.content) for row in stored] == list(
            enumerate(notes, 1)
        )
        assert all(
            row.chat_id == chat_id
            and row.role == "user"
            and row.meta == {"source": "client_history"}
            for row in stored
        )
    db.dispose()
