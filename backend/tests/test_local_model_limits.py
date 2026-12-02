import asyncio
import secrets
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from llama_index.core.schema import NodeWithScore, TextNode

from app.rag.embeddings.local import local_embedding
from app.rag.local_model_http import local_model_endpoint
from app.rag.rerankers.local import local_reranker
from local_embedding_reranker import main as service
from local_embedding_reranker.limits import inference_batches


@pytest.fixture
def client(monkeypatch):
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv("SIDECAR_AUTH_TOKEN", token)
    monkeypatch.setattr(service, "PRE_LOAD_DEFAULT_EMBEDDING_MODEL", False)
    monkeypatch.setattr(service, "PRE_LOAD_DEFAULT_RERANKER_MODEL", False)
    with TestClient(
        service.app, headers={"Authorization": "Bearer " + token}
    ) as client:
        yield client


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("embedding", {"sentences": ["a"] * 33}),
        ("embedding", {"sentences": ["x" * 8193]}),
        ("embedding", {"sentences": ["x" * 8192] * 9}),
        ("reranker", {"query": "x", "passages": ["a"] * 33}),
        ("reranker", {"query": "x" * 8193, "passages": ["a"]}),
        ("reranker", {"query": "x" * 8192, "passages": ["a"] * 8}),
    ],
)
def test_input_limits_run_before_models(client, monkeypatch, route, payload):
    def unexpected(*args, **kwargs):
        pytest.fail("validation allowed inference to start")

    monkeypatch.setattr(service, "get_embedding_model", unexpected)
    monkeypatch.setattr(service, "get_reranker_model", unexpected)
    assert client.post("/api/v1/" + route, json=payload).status_code == 422


def test_body_bound_and_shared_capacity_before_model_access(client, monkeypatch):
    monkeypatch.setattr(service, "MAX_BODY_BYTES", 32)
    limited = client.post("/api/v1/embedding", content=iter([b" " * 17, b" " * 16]))
    assert limited.status_code == 413
    with service.inference_slot():
        assert client.get("/api/v1/healthz").status_code == 200
        for name, payload in (
            ("embedding", {"sentences": ["a"]}),
            ("reranker", {"query": "q", "passages": ["a"]}),
        ):
            response = client.post("/api/v1/" + name, json=payload)
            assert (
                response.status_code == 429 and response.headers["retry-after"] == "1"
            )


def test_compute_capacity_returns_after_error(client, monkeypatch):
    stub = Mock()
    stub.encode.side_effect = ValueError("fixture")
    monkeypatch.setattr(service, "get_embedding_model", lambda **kw: stub)
    with pytest.raises(ValueError, match="fixture"):
        client.post("/api/v1/embedding", json={"sentences": ["hello"]})
    with service.inference_slot():
        pass


def test_client_batches_preserve_embedding_order_and_global_ranking(monkeypatch):
    texts = [str(i) for i in range(75)]
    batches = []

    def post(url, operation, payload):
        assert url == local_model_endpoint(operation)
        batch = payload.get("sentences", payload.get("passages"))
        batches.append(len(batch))
        if operation == "embedding":
            return {"embeddings": [[float(text)] for text in batch]}
        return {"scores": [float(text) for text in batch]}

    async def apost(*args):
        return post(*args)

    monkeypatch.setattr(local_embedding, "post_local_model", post)
    monkeypatch.setattr(local_embedding, "apost_local_model", apost)
    monkeypatch.setattr(local_reranker, "post_local_model", post)
    embed = local_embedding.LocalEmbedding()
    assert embed._get_text_embeddings(texts) == [[float(t)] for t in texts]
    assert asyncio.run(embed._aget_text_embeddings(texts)) == [
        [float(t)] for t in texts
    ]
    nodes = [NodeWithScore(node=TextNode(text=t)) for t in texts]
    result = local_reranker.LocalRerank(top_n=2).postprocess_nodes(
        nodes, query_str="topic"
    )
    assert [node.text for node in result] == ["74", "73"]
    assert batches == [32, 32, 11] * 3


def test_rerank_batch_budget_charges_each_query_pair():
    query = "q" * 8192
    texts = ["x" * 8192] * 9
    batches = list(inference_batches(texts, query=query))
    assert [len(batch) for batch in batches] == [4, 4, 1]
    assert sum(batches, []) == texts
