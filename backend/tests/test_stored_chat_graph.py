from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app.api.routes import chat as routes
from app.auth.users import current_superuser
from app.core.db import get_db_session
from app.rag.chat import chat_service
from app.rag.retrievers.knowledge_graph.schema import KnowledgeGraphRetrievalResult


def test_chat_graph_requires_an_administrator_and_visible_sources(monkeypatch):
    route = next(
        r
        for r in routes.router.routes
        if isinstance(r, APIRoute) and r.name == "get_chat_subgraph"
    )
    assert any(d.call is current_superuser for d in route.dependant.dependencies)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_db_session] = lambda: Mock()
    admin = SimpleNamespace(is_superuser=True, is_active=True, is_verified=True)
    msg = SimpleNamespace(
        chat=SimpleNamespace(
            deleted_at=None,
            engine_options={},
            engine=SimpleNamespace(engine_options={}, deleted_at=None, is_public=True),
        )
    )

    @app.middleware("http")
    async def browser(request, call_next):
        request.state.browser_id = None
        return await call_next(request)

    result = KnowledgeGraphRetrievalResult(
        query="fixture", entities=[], relationships=[]
    )
    stored = Mock(return_value=result)
    fetch = Mock(return_value=msg)
    monkeypatch.setattr(routes.chat_repo, "must_get_message", fetch)
    monkeypatch.setattr(routes, "get_chat_message_subgraph", stored)
    with TestClient(app) as client:
        assert client.get("/chat-messages/1/subgraph").status_code == 401
        fetch.assert_not_called()
        app.dependency_overrides[current_superuser] = lambda: admin
        ok = client.get("/chat-messages/1/subgraph")
        assert ok.status_code == 200 and ok.json()["query"] == "fixture"
        assert ok.headers["cache-control"] == "private, no-store"
        for snapshot, current in [(True, False), (False, True)]:
            msg.chat.engine_options = {"hide_sources": snapshot}
            msg.chat.engine.engine_options = {"hide_sources": current}
            assert client.get("/chat-messages/1/subgraph").status_code == 404
        stored.assert_called_once()


def test_graph_reads_return_only_stored_results(monkeypatch):
    session = Mock()
    message = SimpleNamespace(graph_data={}, chat=SimpleNamespace(engine=Mock()))
    config = Mock()
    monkeypatch.setattr(chat_service.ChatEngineConfig, "from_engine", config)
    read = Mock()
    monkeypatch.setattr(chat_service, "get_graph_data_from_chat_message", read)
    with pytest.raises(HTTPException) as missing:
        chat_service.get_chat_message_subgraph(session, message)
    assert missing.value.status_code == 404
    config.assert_not_called()
    read.assert_not_called()
    message.graph_data = {"version": 1}
    assert chat_service.get_chat_message_subgraph(session, message) is read.return_value
    read.side_effect = ValueError("invalid stored record")
    with pytest.raises(HTTPException) as invalid:
        chat_service.get_chat_message_subgraph(session, message)
    assert invalid.value.status_code == 404
