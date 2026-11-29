import pytest
from fastapi import FastAPI
from pydantic import ValidationError


@pytest.fixture
def models(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "local-configuration-for-router-policy-tests")
    monkeypatch.setenv("TIDB_DATABASE", "router_policy_fixture")
    from app.api.admin_routes.knowledge_base.graph import models

    return models


def test_default_and_boundary_query_parameters(models):
    assert models.GraphSearchRequest(query="example").depth == 2
    cfg = models.KBRetrieveKnowledgeGraphRequest(
        query="example", llm_id=1, retrieval_config={"knowledge_graph": {"depth": 3}}
    )
    assert cfg.retrieval_config.knowledge_graph.depth == 3
    assert (
        models.KnowledgeNeighborRequest(entities_ids=[1], query="example").max_depth
        == 1
    )
    assert models.KnowledgeRequest(query="example", top_k=100).top_k == 100
    assert models.KnowledgeChunkRequest(relationships_ids=[1]).relationships_ids == [1]


@pytest.mark.parametrize(
    "model_name,values",
    [
        ("KnowledgeNeighborRequest", {"entities_ids": []}),
        ("KnowledgeChunkRequest", {"relationships_ids": []}),
        ("GraphSearchRequest", {"depth": 4}),
        (
            "KBRetrieveKnowledgeGraphRequest",
            {"llm_id": 1, "retrieval_config": {"knowledge_graph": {"depth": 4}}},
        ),
        ("KnowledgeNeighborRequest", {"entities_ids": [1], "max_depth": 4}),
        ("KnowledgeNeighborRequest", {"entities_ids": [1], "max_neighbors": 101}),
        ("KnowledgeRequest", {"top_k": 101}),
        ("KnowledgeRequest", {"similarity_threshold": 1.01}),
        ("KnowledgeRequest", {"query": "x" * 8193}),
        ("KnowledgeChunkRequest", {"relationships_ids": list(range(101))}),
    ],
)
def test_work_limits_are_validated_in_request_models(models, model_name, values):
    with pytest.raises(ValidationError):
        getattr(models, model_name).model_validate({"query": "example", **values})


def test_entity_lookup_bounds_are_in_the_registered_api(models):
    from app.api.admin_routes.knowledge_base.graph.knowledge.routes import router

    app = FastAPI()
    app.include_router(router)
    operation = app.openapi()["paths"][
        "/admin/knowledge_bases/{kb_id}/graph/entities/search"
    ]["get"]
    fields = {param["name"]: param for param in operation["parameters"]}
    assert fields["query"]["in"] == "query"
    assert fields["query"]["schema"]["maxLength"] == 8192
    assert fields["top_k"]["schema"]["maximum"] == 100
