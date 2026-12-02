import asyncio
import secrets
from functools import partial
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from llama_index.core.schema import NodeWithScore, TextNode
from pydantic import SecretStr

from app.core.config import settings
from app.rag.embeddings.local.local_embedding import LocalEmbedding
from app.rag.local_model_http import local_model_endpoint, local_model_headers
from app.rag.rerankers.local.local_reranker import LocalRerank
from local_embedding_reranker import main as sidecar


@pytest.fixture
def service(monkeypatch):
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv("SIDECAR_AUTH_TOKEN", token)
    monkeypatch.setattr(settings, "SIDECAR_AUTH_TOKEN", SecretStr(token))
    monkeypatch.setattr(settings, "LOCAL_MODEL_SERVICE_ORIGIN", "https://model.example")
    monkeypatch.setattr(sidecar, "PRE_LOAD_DEFAULT_EMBEDDING_MODEL", False)
    monkeypatch.setattr(sidecar, "PRE_LOAD_DEFAULT_RERANKER_MODEL", False)
    return token


@pytest.mark.parametrize("value", ["", "short", " " * 32])
def test_service_requires_a_configured_credential_before_loading_models(
    monkeypatch, value
):
    monkeypatch.setenv("SIDECAR_AUTH_TOKEN", value)
    monkeypatch.setattr(
        sidecar, "get_embedding_model", lambda **kw: pytest.fail("loaded model")
    )
    with (
        pytest.raises(RuntimeError, match="SIDECAR_AUTH_TOKEN"),
        TestClient(sidecar.app),
    ):
        pass


def test_authentication_precedes_inference_and_body_validation(service):
    with TestClient(sidecar.app) as client:
        assert client.get("/api/v1/healthz").status_code == 200
        for name in ("embedding", "reranker"):
            url = "/api/v1/" + name
            for headers in (
                {},
                {"Authorization": "Bearer " + secrets.token_urlsafe(32)},
            ):
                response = client.post(url, headers=headers)
                assert response.status_code == 401
                assert response.headers["www-authenticate"] == "Bearer"
            valid = ("Authorization", "Bearer " + service)
            assert client.post(url, headers=[valid, valid]).status_code == 401
            assert client.post(url, headers=[valid]).status_code == 422


def test_registered_clients_use_the_authenticated_service(monkeypatch, service):
    def embed(*, sentences, normalize_embeddings, batch_size):
        assert batch_size == 4
        assert sentences == ["example"] and normalize_embeddings is False
        return SimpleNamespace(tolist=lambda: [[0.25]])

    def rank(pairs, *, convert_to_tensor, batch_size):
        assert batch_size == 4
        assert pairs == [("example", "first"), ("example", "second")]
        return SimpleNamespace(tolist=lambda: [0.2, 0.8])

    monkeypatch.setattr(
        sidecar, "get_embedding_model", lambda **kw: SimpleNamespace(encode=embed)
    )
    monkeypatch.setattr(
        sidecar, "get_reranker_model", lambda model_name: SimpleNamespace(predict=rank)
    )
    with TestClient(sidecar.app) as server:

        def deliver(request):
            served = server.request(
                request.method,
                request.url.path,
                content=request.content,
                headers=request.headers,
            )
            return httpx.Response(
                served.status_code, headers=served.headers, content=served.content
            )

        transport = httpx.MockTransport(deliver)
        monkeypatch.setattr(httpx, "Client", partial(httpx.Client, transport=transport))
        monkeypatch.setattr(
            httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport)
        )
        embedding = LocalEmbedding(normalize_embeddings=False)
        assert embedding.get_query_embedding("example") == [0.25]
        assert asyncio.run(embedding.aget_query_embedding("example")) == [0.25]
        reranker = LocalRerank(top_n=1)
        nodes = [NodeWithScore(node=TextNode(text=t)) for t in ("first", "second")]
        result = reranker.postprocess_nodes(nodes, query_str="example")
        assert [(n.text, n.score) for n in result] == [("second", 0.8)]


def test_token_stays_with_configured_endpoint(monkeypatch, service):
    url = local_model_endpoint("embedding")
    assert local_model_headers(url, "embedding") == {
        "Authorization": "Bearer " + service
    }
    for other in (
        url + "/more",
        url + "?view=1",
        "https://custom.example/api/v1/embedding",
    ):
        assert local_model_headers(other, "embedding") == {}
    seen = []

    def redirect(request):
        seen.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://custom.example/next"})

    transport = httpx.MockTransport(redirect)
    monkeypatch.setattr(httpx, "Client", partial(httpx.Client, transport=transport))
    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport)
    )
    model = LocalEmbedding(api_url=url)
    with pytest.raises(httpx.HTTPStatusError):
        model.get_query_embedding("example")
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(model.aget_query_embedding("example"))
    assert seen == [url, url]


@pytest.mark.parametrize(
    "origin",
    [
        "http://model.example",
        "https://user@model.example",
        "https://model.example/path",
    ],
)
def test_rejects_unsafe_managed_origin(monkeypatch, service, origin):
    monkeypatch.setattr(settings, "LOCAL_MODEL_SERVICE_ORIGIN", origin)
    with pytest.raises(ValueError):
        local_model_headers(local_model_endpoint("embedding"), "embedding")


@pytest.mark.parametrize(
    "origin",
    [
        "http://local-embedding-reranker:5001",
        "http://127.0.0.1:5002",
        "http://[::1]:5002",
    ],
)
def test_private_transports_accept_the_deployment_credential(
    monkeypatch, service, origin
):
    monkeypatch.setattr(settings, "LOCAL_MODEL_SERVICE_ORIGIN", origin)
    assert local_model_headers(local_model_endpoint("reranker"), "reranker") == {
        "Authorization": "Bearer " + service
    }


@pytest.mark.parametrize("value", [None, "old-placeholder", "x" * 32 + "\n"])
def test_invalid_credentials_fail_without_disclosing_value(monkeypatch, value):
    monkeypatch.setattr(
        settings, "SIDECAR_AUTH_TOKEN", SecretStr(value) if value else None
    )
    with pytest.raises(
        ValueError, match="^Set a valid SIDECAR_AUTH_TOKEN for the local model service$"
    ):
        local_model_headers(local_model_endpoint("reranker"), "reranker")
