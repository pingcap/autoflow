from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException, Request, Response
from fastapi_pagination import Params
from sqlmodel import Session, create_engine, select

from app.api.routes import chat as routes
from app.api.routes import feedback
from app.models import ChatVisibility, Feedback
from app.models.recommend_question import RecommendQuestion
from app.rag.chat import chat_service
from app.repositories import feedback_repo


def req(browser_id):
    request = Request({"type": "http"})
    request.state.browser_id = browser_id
    return request


@pytest.fixture
def message(monkeypatch):
    chat = SimpleNamespace(
        deleted_at=None,
        visibility=ChatVisibility.PUBLIC,
        engine=SimpleNamespace(deleted_at=None, is_public=True),
        user_id=None,
        browser_id="h2.fixture-one",
    )
    msg = SimpleNamespace(id=1, chat_id=uuid4(), chat=chat, content="Example")
    monkeypatch.setattr(routes.chat_repo, "get_message", lambda *_: msg)
    return msg


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE chat_messages (id integer PRIMARY KEY)")
        conn.exec_driver_sql("INSERT INTO chat_messages VALUES (1)")
        conn.exec_driver_sql(
            "CREATE TABLE feedbacks (id integer PRIMARY KEY, origin text)"
        )
        conn.exec_driver_sql(
            "INSERT INTO feedbacks VALUES (1,NULL),(2,'example'),(3,'example')"
        )
        RecommendQuestion.__table__.create(conn)
    with Session(engine) as sess:
        yield sess
    engine.dispose()


def test_shared_reader_can_read_cached_questions_without_calling_model(
    db, message, monkeypatch
):
    provider = Mock()
    monkeypatch.setattr(chat_service.ChatEngineConfig, "from_engine", provider)
    response = Response()
    for supplied in (None, uuid4()):
        with pytest.raises(HTTPException) as unavailable:
            routes.get_recommended_questions(
                req("h2.reader"), response, db, None, 1, supplied
            )
        assert (unavailable.value.status_code, unavailable.value.detail) == (
            404,
            "Message not found",
        )
    assert (
        routes.get_recommended_questions(
            req("h2.reader"), response, db, None, 1, message.chat_id
        )
        == []
    )
    db.add(RecommendQuestion(chat_message_id=1, questions=["Saved?"]))
    db.commit()
    assert routes.get_recommended_questions(
        req("h2.reader"), response, db, None, 1, message.chat_id
    ) == ["Saved?"]
    assert response.headers["cache-control"] == "private, no-store"
    assert "X-Recommendations-Cache" not in response.headers
    args = (req("h2.reader"), response, db, None, 1)
    for supplied in (None, uuid4()):
        for refresh in (True, False):
            with pytest.raises(HTTPException) as missing:
                routes.refresh_recommended_questions(
                    *args, refresh=refresh, shared_chat_id=supplied
                )
            assert missing.value.status_code == 404
    assert routes.refresh_recommended_questions(
        *args, refresh=False, shared_chat_id=message.chat_id
    ) == ["Saved?"]
    with pytest.raises(HTTPException) as error:
        routes.refresh_recommended_questions(*args, shared_chat_id=message.chat_id)
    assert error.value.status_code == 403
    provider.assert_not_called()


def test_creator_can_generate_and_refresh_without_losing_previous_result(
    db, message, monkeypatch
):
    config = Mock()
    config.further_questions = True
    config.llm.further_questions_prompt = "Questions for {{ chat_message_content }}"
    model = config.get_llama_llm.return_value
    model.predict.side_effect = [
        "First?",
        RuntimeError("fixture provider offline"),
        "## malformed result",
        "Second?",
    ]
    monkeypatch.setattr(
        chat_service.ChatEngineConfig, "from_engine", lambda *_a, **_kw: config
    )
    args = (req("h2.fixture-one"), Response(), db, None, 1)
    limiter = Mock()
    monkeypatch.setattr(
        "app.security.generation.get_generation_limiter", lambda: limiter
    )
    assert routes.get_recommended_questions(*args) == []
    assert args[1].headers["X-Recommendations-Cache"] == "miss"
    limiter.acquire.assert_not_called()
    model.predict.assert_not_called()
    assert routes.refresh_recommended_questions(*args, refresh=False) == ["First?"]
    assert routes.refresh_recommended_questions(*args, refresh=False) == ["First?"]
    assert routes.get_recommended_questions(*args) == ["First?"]
    assert limiter.acquire.call_count == 1
    with pytest.raises(HTTPException):
        routes.refresh_recommended_questions(*args)
    assert chat_service.read_chat_message_recommend_questions(db, 1) == ["First?"]
    assert routes.refresh_recommended_questions(*args) == ["Second?"]
    assert chat_service.read_chat_message_recommend_questions(db, 1) == ["Second?"]
    assert model.predict.call_count == 4
    assert limiter.acquire.call_count == 3
    assert limiter.acquire.return_value.close.call_count == 3


def test_empty_cached_list_requires_no_generation(db, message):
    db.add(RecommendQuestion(chat_message_id=1, questions=[]))
    db.commit()
    args = (req("h2.fixture-one"), Response(), db, None, 1)
    assert routes.get_recommended_questions(*args) == []
    assert "X-Recommendations-Cache" not in args[1].headers
    assert routes.refresh_recommended_questions(*args, refresh=False) == []


@pytest.mark.parametrize("options", [{}, {"further_questions": False}])
def test_disabled_engine_skips_generation_and_preserves_saved_questions(
    db, message, monkeypatch, options
):
    limiter = Mock()
    monkeypatch.setattr(
        "app.security.generation.get_generation_limiter", lambda: limiter
    )
    message.chat.engine.engine_options = options
    message.chat.engine.llm = None
    message.chat.engine.fast_llm = None
    message.chat.engine.reranker = None
    resolve_model = Mock(side_effect=AssertionError("unexpected model lookup"))
    monkeypatch.setattr(chat_service.ChatEngineConfig, "get_llama_llm", resolve_model)
    args = (req("h2.fixture-one"), Response(), db, None, 1)
    assert routes.get_recommended_questions(*args) == []
    assert routes.refresh_recommended_questions(*args) == []
    assert chat_service.read_chat_message_recommend_questions(db, 1) is None

    db.add(RecommendQuestion(chat_message_id=1, questions=["Previously saved?"]))
    db.commit()
    assert routes.refresh_recommended_questions(*args) == []
    assert routes.get_recommended_questions(*args) == ["Previously saved?"]
    resolve_model.assert_not_called()
    limiter.acquire.assert_not_called()


def test_feedback_requires_current_chat_access_and_ownership(message, monkeypatch):
    db = Mock()
    data = feedback.FeedbackRequest(feedback_type="like", comment="Useful")
    with pytest.raises(HTTPException) as other:
        feedback.feedback(req("h2.reader"), db, None, 1, data, None, None)
    assert other.value.status_code == 404
    db.add.assert_not_called()
    feedback.feedback(req("h2.fixture-one"), db, None, 1, data, None, None)
    assert db.add.call_args.args[0].chat_id == message.chat_id
    db.commit.assert_called_once()
    message.chat.engine.is_public = False
    with pytest.raises(HTTPException) as hidden:
        feedback.feedback(req("h2.fixture-one"), db, None, 1, data, None, None)
    monkeypatch.setattr(routes.chat_repo, "get_message", lambda *_: None)
    with pytest.raises(HTTPException) as missing:
        feedback.feedback(req("h2.fixture-one"), db, None, 1, data, None, None)
    assert (missing.value.status_code, missing.value.detail) == (
        hidden.value.status_code,
        hidden.value.detail,
    )
    db.commit.assert_called_once()


def test_feedback_persists_only_bounded_origins_and_groups_attribution(message):
    engine = create_engine("sqlite://")
    Feedback.__table__.create(engine)
    data = feedback.FeedbackRequest(feedback_type="like", comment="Useful")
    try:
        with Session(engine) as session:
            for origin, referer in [
                ("HTTPS://DOCS.EXAMPLE.TEST:443", "https://ignored.example.test/page"),
                (None, "https://docs.example.test/" + "x" * 300 + "?source=example"),
                ("https://name:pass@example.test/old", None),
                (None, "https://example.test/" + "x" * 8200),
                (None, None),
            ]:
                feedback.feedback(
                    req("h2.fixture-one"), session, None, 1, data, origin, referer
                )
            stored = session.exec(select(Feedback.origin).order_by(Feedback.id)).all()
            assert stored == [
                "https://docs.example.test",
                "https://docs.example.test",
                "unknown",
                "unknown",
                None,
            ]
            page = feedback_repo.list_feedback_origins(session, params=Params())
            assert {item.origin: item.feedbacks for item in page.items} == {
                "https://docs.example.test": 2,
                "unknown": 2,
            }
            assert page.total == 2
    finally:
        engine.dispose()


def test_missing_origin_does_not_break_admin_origin_list(db):
    page = feedback_repo.list_feedback_origins(db, params=Params())
    assert [(i.origin, i.feedbacks) for i in page.items] == [("example", 2)]
    assert page.total == 1
