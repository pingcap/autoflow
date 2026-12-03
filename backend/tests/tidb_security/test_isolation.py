import asyncio
from uuid import uuid4

import pytest
from sqlmodel import Session

from app.models import User, Chat, ChatEngine, ChatMessage, ApiKey, ChatVisibility
from app.repositories import chat_repo
from tests.security.test_answer_cache import OWNER, cache_answer, current, lookups
from tests.security.test_session_revocation import scenario


def test_tidb_model_context_preserves_short_text_and_limits_long_text(database):
    with Session(database) as session:
        engine = ChatEngine(name="fixture")
        session.add(engine)
        session.commit()
        chat = chat_repo.create(
            session, Chat(title="Meeting notes", engine_id=engine.id)
        )
        short = "Agenda"
        multilingual = "会" * 7000
        tail = "a" * 19999 + "。"
        for text in (short, multilingual, "prefix" + tail):
            chat_repo.create_message(
                session, chat, ChatMessage(role="user", content=text)
            )
        assert chat_repo.get_context_messages(session, chat, 40000) == [
            ("user", short),
            ("user", multilingual),
            ("user", tail),
        ]


@pytest.mark.parametrize("rollback", [False, True])
def test_tidb_password_revocation_and_late_issuance_are_atomic(database, rollback):
    url = database.url.set(drivername="mysql+asyncmy").render_as_string(
        hide_password=False
    )
    asyncio.run(
        scenario(
            fail_revoke=rollback,
            database_url=url,
            db_timezone="+08:00" if rollback else "-08:00",
        )
    )


def test_tidb_answer_cache_json_filters_preserve_each_principal_boundary(database):
    other = uuid4()
    with Session(database, expire_on_commit=False) as session:
        session.add(
            User(id=OWNER, email="owner@example.test", hashed_password="fixture")
        )
        session.add(
            User(id=other, email="other@example.test", hashed_password="fixture")
        )
        session.add(ChatEngine(id=1, name="fixture-one"))
        session.add(ChatEngine(id=2, name="fixture-two"))
        session.commit()
        for key in [8, 9]:
            session.add(
                ApiKey(
                    id=key,
                    user_id=OWNER,
                    description="fixture",
                    api_key_display="fixture",
                    hashed_secret=f"fixture-{key}",
                )
            )
        session.commit()
        own = cache_answer(session)
        assert lookups(session, current()) == [[own], [own]]
        for changes in [
            {"user_id": other},
            {"engine_id": 2},
            {"visibility": ChatVisibility.PUBLIC},
            {"user_id": None, "browser_id": "guest-a"},
            {"api_key_id": 9},
        ]:
            cache_answer(session, chat_changes=changes)
        assert lookups(session, current()) == [[own], [own]]
        machine = cache_answer(session, chat_changes={"api_key_id": 8})
        assert lookups(session, current(api_key_id=8)) == [[machine], [machine]]
        guest = cache_answer(
            session, chat_changes={"user_id": None, "browser_id": "guest-b"}
        )
        assert lookups(session, current(user_id=None, browser_id="guest-b")) == [
            [guest],
            [guest],
        ]
        assert lookups(session, current(user_id=None, browser_id="unrelated")) == [
            [],
            [],
        ]
