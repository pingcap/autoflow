from contextlib import nullcontext
from unittest.mock import Mock
from uuid import uuid4

import pytest
import requests
from sqlmodel import Session, create_engine

from app.core.config import settings
from app.models import Chat, ChatMessage
from app.rag.chat import chat_flow
from app.rag.chat.config import ChatEngineConfig


@pytest.mark.parametrize(
    "outcome",
    ["disabled", "success", "timeout", "http", "invalid-json", "missing-id", "trace"],
)
def test_completed_answer_is_saved_when_verification_is_optional(
    outcome, monkeypatch, caplog
):
    engine = create_engine("sqlite://")
    ChatMessage.__table__.create(engine)
    chat_id = uuid4()
    verifier_url = "https://verifier.example.test/jobs"
    provider = Mock()
    response = Mock()
    provider.return_value = nullcontext(response)
    response.json.return_value = {"job_id": 42}
    if outcome == "timeout":
        provider.side_effect = requests.Timeout("private-provider-detail")
    elif outcome == "http":
        response.raise_for_status.side_effect = requests.HTTPError(
            "private-provider-detail"
        )
    elif outcome == "invalid-json":
        response.json.side_effect = ValueError("private-provider-detail")
    elif outcome == "missing-id":
        response.json.return_value = {}
    monkeypatch.setattr(
        settings, "EXTERNAL_ENGINE_ALLOWED_ORIGINS", ["https://verifier.example.test"]
    )
    transport = Mock(post=provider)
    monkeypatch.setattr(
        chat_flow, "external_engine_session", lambda *_a, **_kw: nullcontext(transport)
    )

    flow = chat_flow.ChatFlow.__new__(chat_flow.ChatFlow)
    flow.engine_config = ChatEngineConfig(
        post_verification_url=None if outcome == "disabled" else verifier_url,
    )
    flow._trace_manager = Mock()
    flow._trace_manager.span.return_value = nullcontext(Mock())
    if outcome == "trace":
        flow._trace_manager.span.side_effect = RuntimeError("private-provider-detail")
    flow.user_question = "Sample question"
    flow.db_chat_obj = Chat(id=chat_id, title="Sample chat")
    with Session(engine, expire_on_commit=False) as session:
        flow.db_session = session
        user = ChatMessage(
            id=1, role="user", chat_id=chat_id, content=flow.user_question
        )
        assistant = ChatMessage(id=2, role="assistant", chat_id=chat_id, content="")
        events = list(flow._chat_finish(assistant, user, "Completed answer"))
        assert events[-1].payload.assistant_message.content == "Completed answer"

    with engine.connect() as conn:
        saved = conn.exec_driver_sql(
            "SELECT role, content, post_verification_result_url, finished_at "
            "FROM chat_messages ORDER BY id"
        ).all()
    engine.dispose()
    assert [(role, content) for role, content, _, _ in saved] == [
        ("user", "Sample question"),
        ("assistant", "Completed answer"),
    ]
    assert all(row.finished_at is not None for row in saved)
    assert saved[1].post_verification_result_url == (
        f"{verifier_url}/42" if outcome == "success" else None
    )
    if outcome in ("disabled", "trace"):
        provider.assert_not_called()
    else:
        provider.assert_called_once()
    if outcome not in ("disabled", "success"):
        assert "Post-verification unavailable" in caplog.text
        assert "private-provider-detail" not in caplog.text
