from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from starlette.requests import Request
from sqlmodel import Session, create_engine

from app.api.routes import chat
from app.repositories.chat import chat_repo
from app.security.chat_origin import chat_origin


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("HTTPS://Docs.Example.Test:443", "https://docs.example.test"),
        (
            "https://docs.example.test:8443/a?q=one#section",
            "https://docs.example.test:8443",
        ),
        ("http://localhost:3000/about", "http://localhost:3000"),
        ("https://bücher.example/", "https://xn--bcher-kva.example"),
        ("https://xn--bcher-kva.example", "https://xn--bcher-kva.example"),
        ("http://[2001:db8::1]:80/path", "http://[2001:db8::1]"),
        ("null", "unknown"),
        (None, "unknown"),
        ("local file", "unknown"),
        ("https://example.test:99999/", "unknown"),
    ],
)
def test_origin_labels(source, expected):
    assert chat_origin(source) == expected


@pytest.mark.parametrize("header", ["origin", "referer"])
def test_chat_creation_passes_only_the_origin_to_storage(monkeypatch, header):
    request = Request(
        {
            "type": "http",
            "headers": [(header.encode(), b"https://docs.example.test/start?q=hello")],
        }
    )
    request.state.browser_id = "fixture"
    flow = Mock()
    flow.return_value.chat.return_value = iter(())
    monkeypatch.setattr(chat, "ChatFlow", flow)
    monkeypatch.setattr(chat, "get_final_chat_result", lambda _: "done")
    data = SimpleNamespace(
        chat_id=None, messages=[], chat_engine="default", stream=False
    )
    assert chat.chats(request, Mock(), None, data) == "done"
    assert flow.call_args.kwargs["origin"] == "https://docs.example.test"


def test_historical_origins_merge_without_losing_daily_counts():
    engine = create_engine("sqlite://")
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "CREATE TABLE chats (id INTEGER PRIMARY KEY, created_at DATETIME, origin TEXT)"
            )
            origins = [
                "https://docs.example.test",
                "https://docs.example.test/a?q=example",
                "HTTPS://DOCS.EXAMPLE.TEST:443/b",
                None,
                "legacy import",
                "evaluation",
            ]
            for origin in origins:
                conn.exec_driver_sql(
                    "INSERT INTO chats (created_at, origin) VALUES ('2025-02-17 12:00:00', ?)",
                    (origin,),
                )
        with Session(engine) as session:
            result = chat_repo.chat_trend_by_origin(
                session, date(2025, 2, 17), date(2025, 2, 17)
            )
            assert len(result) == 1
            assert result[0] == {
                "date": "2025-02-17",
                "https://docs.example.test": 3,
                "unknown": 2,
                "evaluation": 1,
            }
    finally:
        engine.dispose()
