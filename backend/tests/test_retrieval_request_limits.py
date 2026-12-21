from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.admin_routes import legacy_retrieve
from app.api.admin_routes.knowledge_base.chunk import routes as single_kb
from app.api.deps import current_superuser, get_db_session
from app.auth.users import retrieval_user
from app.api.routes.retrieve import routes


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    for router in (routes.router, single_kb.router, legacy_retrieve.router):
        app.include_router(router)
    app.dependency_overrides[get_db_session] = lambda: object()
    app.dependency_overrides[current_superuser] = lambda: object()
    app.dependency_overrides[retrieval_user] = lambda: object()
    chunks = Mock()
    chunks.return_value.retrieve_chunks.return_value = {"chunks": []}
    graph = Mock()
    graph.return_value.retrieve_knowledge_graph.return_value = {
        "entities": [],
        "relationships": [],
    }
    monkeypatch.setattr(routes, "get_llm_or_default", Mock())
    monkeypatch.setattr(routes, "ChunkFusionRetriever", chunks)
    monkeypatch.setattr(routes, "KnowledgeGraphFusionRetriever", graph)
    monkeypatch.setattr(single_kb, "ChunkSimpleRetriever", chunks)
    legacy = Mock()
    monkeypatch.setattr(legacy_retrieve, "get_override_engine_config", legacy)
    return TestClient(app), chunks, graph, legacy


def test_registered_chunk_request_accepts_defaults_and_explicit_limits(client):
    http, chunks, _, _ = client
    for vector in (
        {},
        {"top_k": 100, "oversampling_factor": None, "score_threshold": 0.5},
    ):
        response = http.post(
            "/retrieve/chunks",
            json={
                "query": "Meeting notes",
                "retrieval_config": {
                    "knowledge_base_ids": [1],
                    "vector_search": vector,
                },
            },
        )
        assert response.status_code == 200
        config = chunks.call_args.kwargs["config"]
        assert config.oversampling_factor == 5
        assert config.score_threshold == vector.get("score_threshold")
        assert config.top_k == vector.get("top_k", 10)


def test_depth_boundary_reaches_graph_retriever(client):
    http, _, graph, _ = client
    response = http.post(
        "/retrieve/knowledge_graph",
        json={
            "query": "Project schedule",
            "retrieval_config": {
                "knowledge_base_ids": [1, 2],
                "knowledge_graph": {"depth": 3},
            },
        },
    )
    assert response.status_code == 200
    assert graph.call_args.kwargs["config"].depth == 3
    graph.return_value.retrieve_knowledge_graph.assert_called_once_with(
        "Project schedule"
    )


@pytest.mark.parametrize(
    "route,config,query",
    [
        ("knowledge_graph", {"knowledge_graph": {"depth": 4}}, "Agenda"),
        (
            "knowledge_graph",
            {"knowledge_graph": {}, "knowledge_base_ids": list(range(11))},
            "Agenda",
        ),
        ("knowledge_graph", {"knowledge_graph": {}}, ""),
        ("chunks", {"vector_search": {}}, "a" * 8193),
        ("chunks", {"vector_search": {"top_k": 101}}, "Agenda"),
        ("chunks", {"vector_search": {"similarity_top_k": 101}}, "Agenda"),
        ("chunks", {"vector_search": {"oversampling_factor": 11}}, "Agenda"),
        ("chunks", {"vector_search": {"reranker": {"top_n": 101}}}, "Agenda"),
    ],
)
def test_invalid_retrieval_stops_before_work(client, route, config, query):
    http, chunks, graph, _ = client
    response = http.post(
        "/retrieve/" + route,
        json={
            "query": query,
            "retrieval_config": {"knowledge_base_ids": [1], **config},
        },
    )
    assert response.status_code == 422
    chunks.assert_not_called()
    graph.assert_not_called()


def test_single_kb_and_deprecated_routes_apply_the_same_limits(client):
    http, chunks, _, legacy = client
    single = http.post(
        "/admin/knowledge_base/1/chunks/retrieve",
        json={"query": "Agenda", "retrieval_config": {"vector_search": {"top_k": 101}}},
    )
    assert single.status_code == 422
    for route in ("/admin/retrieve/documents", "/admin/embedding_retrieve"):
        assert (
            http.get(
                route, params={"question": "Agenda", "similarity_top_k": 101}
            ).status_code
            == 422
        )
    assert (
        http.post(
            "/admin/embedding_retrieve",
            json={"query": "Agenda", "oversampling_factor": 11},
        ).status_code
        == 422
    )
    chunks.assert_not_called()
    legacy.assert_not_called()
