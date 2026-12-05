from contextlib import nullcontext
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlmodel import Session, create_engine

from app.core.config import settings
from app.models import Chat, ChatEngine, ChatMessage
from app.rag.chat import chat_flow
from app.rag.chat.config import ChatEngineConfig


def saved_engine(database, url):
    ChatEngine.__table__.create(database)
    with Session(database, expire_on_commit=False) as setup:
        engine = ChatEngine(
            name="Fixture", engine_options={"post_verification_url": url}
        )
        setup.add(engine)
        setup.commit()
        return engine


@pytest.mark.parametrize(
    "outcome",
    [
        "disabled",
        "success",
        "global-off",
        "public-off",
        "missing-policy-table",
        "timeout",
        "http",
        "invalid-json",
        "missing-id",
        "trace",
    ],
)
def test_completed_answer_is_saved_when_verification_is_optional(
    outcome, monkeypatch, caplog
):
    engine = create_engine("sqlite://")
    ChatMessage.__table__.create(engine)
    if outcome != "missing-policy-table":
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "CREATE TABLE site_settings (name TEXT PRIMARY KEY, value JSON)"
            )
            for name, enabled in [
                ("enable_post_verifications", outcome != "global-off"),
                ("enable_post_verifications_for_widgets", outcome != "public-off"),
            ]:
                conn.execute(
                    text("INSERT INTO site_settings VALUES (:name, :value)"),
                    {"name": name, "value": "true" if enabled else "false"},
                )
    chat_id = uuid4()
    verifier_url = "https://verifier.example.test/jobs"
    provider = Mock()
    provider.return_value = {"job_id": 42}
    if outcome == "timeout":
        provider.side_effect = TimeoutError("private-provider-detail")
    elif outcome == "http":
        provider.side_effect = ValueError("private-provider-detail")
    elif outcome == "invalid-json":
        provider.side_effect = ValueError("private-provider-detail")
    elif outcome == "missing-id":
        provider.return_value = {}
    monkeypatch.setattr(chat_flow, "post_service_json", provider)

    flow = chat_flow.ChatFlow.__new__(chat_flow.ChatFlow)
    monkeypatch.setattr(
        settings, "VERIFICATION_ALLOWED_ORIGINS", ["https://verifier.example.test"]
    )
    flow.db_chat_engine = saved_engine(engine, verifier_url)
    flow.api_key_id = None
    flow.user = None
    flow.internal_evaluation = False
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
        assert events[-1].payload.assistant_message.post_verification_result_url is None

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
    if outcome in ("disabled", "global-off", "public-off", "missing-policy-table"):
        flow._trace_manager.span.assert_not_called()
    if outcome in (
        "disabled",
        "global-off",
        "public-off",
        "missing-policy-table",
        "trace",
    ):
        provider.assert_not_called()
    else:
        provider.assert_called_once()
    if outcome not in ("disabled", "success", "global-off", "public-off"):
        assert "Post-verification unavailable" in caplog.text
        assert "private-provider-detail" not in caplog.text


def test_verification_uses_committed_settings_and_server_side_context(
    tmp_path, monkeypatch
):
    db = create_engine(f"sqlite:///{tmp_path / 'settings.db'}")
    with db.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE site_settings (name TEXT PRIMARY KEY, value JSON)"
        )
    verifier_url = "https://verifier.example.test/jobs"
    provider = Mock(return_value={"job_id": 42})
    monkeypatch.setattr(
        settings, "VERIFICATION_ALLOWED_ORIGINS", ["https://verifier.example.test"]
    )
    monkeypatch.setattr(chat_flow, "post_service_json", provider)
    flow = chat_flow.ChatFlow.__new__(chat_flow.ChatFlow)
    flow.db_chat_engine = saved_engine(db, verifier_url)
    flow.engine_config = ChatEngineConfig(post_verification_url=verifier_url)
    flow._trace_manager = Mock()
    flow._trace_manager.span.return_value = nullcontext(Mock())
    chat_id = uuid4()

    def check_dispatch(*, evaluations, public):
        for internal, expected in ((True, evaluations), (False, public)):
            flow.internal_evaluation = internal
            provider.reset_mock()
            result = flow._post_verification(
                "Sample question", "Sample answer", chat_id, 1
            )
            if expected:
                provider.assert_called_once()
                assert result == f"{verifier_url}/42"
            else:
                provider.assert_not_called()
                assert result is None

    with Session(db) as chat:
        flow.db_session = chat
        check_dispatch(evaluations=False, public=False)
        with db.begin() as writer:
            writer.exec_driver_sql(
                "INSERT INTO site_settings VALUES ('enable_post_verifications_for_widgets','true')"
            )
        check_dispatch(evaluations=False, public=False)
        with db.begin() as writer:
            writer.exec_driver_sql(
                "INSERT INTO site_settings VALUES ('enable_post_verifications','true')"
            )
        check_dispatch(evaluations=True, public=True)
        with db.begin() as writer:
            writer.exec_driver_sql(
                "DELETE FROM site_settings WHERE name='enable_post_verifications_for_widgets'"
            )
        check_dispatch(evaluations=True, public=False)
        with db.begin() as writer:
            writer.exec_driver_sql(
                "UPDATE site_settings SET value='false' WHERE name='enable_post_verifications'"
            )
        check_dispatch(evaluations=False, public=False)
        with db.begin() as writer:
            writer.exec_driver_sql(
                """UPDATE site_settings SET value='"true"' WHERE name='enable_post_verifications'"""
            )
        check_dispatch(evaluations=False, public=False)
    db.dispose()
