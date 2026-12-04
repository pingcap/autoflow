import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import httpx
import pytest
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from app.core.config import settings
from app.rag.rerankers.baisheng.baisheng_reranker import BaishengRerank
from app.rag.rerankers.vllm.vllm_reranker import VLLMRerank
from app.security import service_http

ORIGIN = "https://rank.example.test"


@pytest.mark.parametrize(
    "endpoint,origins,local_http",
    [
        (ORIGIN, [], False),
        (ORIGIN + ":444", [ORIGIN], False),
        (ORIGIN + "/rank?name=fixture", [ORIGIN], False),
        (ORIGIN + "/rank#fragment", [ORIGIN], False),
        ("http://rank.example.test", ["http://rank.example.test"], True),
        ("http://localhost", ["http://localhost"], False),
    ],
)
def test_endpoint_policy_checked_before_io(monkeypatch, endpoint, origins, local_http):
    monkeypatch.setattr(
        httpx, "AsyncHTTPTransport", lambda **kw: pytest.fail("Unexpected transport")
    )
    with pytest.raises(ValueError):
        service_http.post_service_json(
            endpoint, {}, allowed_origins=origins, local_http=local_http, seconds=1
        )


def test_oversized_request_and_local_bearer_are_rejected_before_io(monkeypatch):
    origin = "http://127.0.0.1"
    monkeypatch.setattr(
        httpx, "AsyncHTTPTransport", lambda **kw: pytest.fail("Unexpected transport")
    )
    for data, token in [
        ({"q": "abc"}, "fixture"),
        ({"q": "x" * service_http.MAX_REQUEST_BYTES}, None),
    ]:
        with pytest.raises(ValueError):
            service_http.post_service_json(
                origin,
                data,
                allowed_origins=[origin],
                token=token,
                local_http=True,
                seconds=1,
            )


def test_vllm_scores_with_real_loopback_service_and_no_proxy(monkeypatch):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            received.append(
                (
                    self.path,
                    self.headers.get("Authorization"),
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                )
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"score":0.2},{"score":0.9}]}')

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            origin = f"http://127.0.0.1:{server.server_port}"
            monkeypatch.setattr(settings, "RERANKER_ALLOWED_ORIGINS", [origin])
            monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
            monkeypatch.setenv("NO_PROXY", "")
            model = VLLMRerank(model="sample", base_url=origin + "/models/", top_n=1)
            nodes = [NodeWithScore(node=TextNode(text=t)) for t in ("first", "second")]
            result = model.postprocess_nodes(
                nodes, query_bundle=QueryBundle("question")
            )
            assert [(node.text, node.score) for node in result] == [("second", 0.9)]
            assert received == [
                (
                    "/models/v1/score",
                    None,
                    {
                        "text_1": "question",
                        "text_2": ["first", "second"],
                        "model": "sample",
                    },
                )
            ]
        finally:
            server.shutdown()
            thread.join(timeout=2)


class Reply(httpx.AsyncByteStream):
    def __init__(self, parts):
        self.parts = parts
        self.closed = False

    async def __aiter__(self):
        for part in self.parts:
            if isinstance(part, float):
                await asyncio.sleep(part)
            else:
                yield part

    async def aclose(self):
        self.closed = True


def mock_reply(monkeypatch, status, headers, parts):
    stream, requests = Reply(parts), []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, headers=headers, stream=stream)

    def factory(**kwargs):
        assert kwargs == {"trust_env": False}
        return httpx.MockTransport(handler)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", factory)
    return stream, requests


@pytest.mark.parametrize(
    "status,headers,parts,error",
    [
        (307, {"Location": "/other"}, [], ValueError),
        (401, {}, [b"private fixture detail"], ValueError),
        (200, {"Content-Encoding": "gzip"}, [], ValueError),
        (200, {"Content-Length": "1000000"}, [], ValueError),
        (200, {}, [b"x" * 40000, b"x" * 40000], ValueError),
        (200, {}, [0.15, b"{}"], TimeoutError),
        (200, {}, [b"[]"], ValueError),
    ],
)
def test_json_limits_and_cleanup(monkeypatch, status, headers, parts, error):
    stream, requests = mock_reply(monkeypatch, status, headers, parts)
    with pytest.raises(error) as exc:
        service_http.post_service_json(
            ORIGIN + "/jobs",
            {},
            allowed_origins=[ORIGIN],
            seconds=0.04,
            token="fixture",
        )
    assert len(requests) == 1 and stream.closed
    assert requests[0].headers["Authorization"] == "Bearer fixture"
    assert "private fixture detail" not in str(exc.value)


def test_baisheng_reranks_using_only_its_own_allowed_origin(monkeypatch):
    monkeypatch.setattr(settings, "VERIFICATION_ALLOWED_ORIGINS", [ORIGIN])
    monkeypatch.setattr(settings, "RERANKER_ALLOWED_ORIGINS", [])
    stream, requests = mock_reply(monkeypatch, 200, {}, [b'{"scores":[0.75]}'])
    model = BaishengRerank(api_url=ORIGIN + "/rank", api_key="fixture", top_n=1)
    nodes = [NodeWithScore(node=TextNode(text="sample"))]
    with pytest.raises(ValueError):
        model.postprocess_nodes(nodes, query_bundle=QueryBundle("question"))
    assert not requests
    monkeypatch.setattr(settings, "RERANKER_ALLOWED_ORIGINS", [ORIGIN])
    result = model.postprocess_nodes(nodes, query_bundle=QueryBundle("question"))
    assert result[0].score == 0.75 and stream.closed
    assert json.loads(requests[0].content)["sentences"] == ["sample"]
    assert requests[0].headers["Authorization"] == "Bearer fixture"


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        1.25,
        {},
        ".",
        "..",
        "job/other",
        "https://other.example.test",
        "a" * 256,
    ],
)
def test_verification_receipt_is_one_path_component(value):
    with pytest.raises(ValueError):
        service_http.verification_result_url(ORIGIN + "/jobs", value)


@pytest.mark.parametrize("value", [42, "job-31_a.7"])
def test_verification_result_stays_under_registered_endpoint(value):
    assert (
        service_http.verification_result_url(ORIGIN + "/jobs/", value)
        == f"{ORIGIN}/jobs/{value}"
    )


@pytest.mark.parametrize(
    "model,payload",
    [
        (BaishengRerank(api_url=ORIGIN), {"scores": ["private fixture detail"]}),
        (BaishengRerank(api_url=ORIGIN), {"scores": []}),
        (VLLMRerank(base_url=ORIGIN), {"data": [{"score": None}]}),
        (VLLMRerank(base_url=ORIGIN), {"data": [True]}),
    ],
)
def test_invalid_scores_return_safe_provider_error(monkeypatch, model, payload):
    monkeypatch.setattr(settings, "RERANKER_ALLOWED_ORIGINS", [ORIGIN])
    stream, _ = mock_reply(monkeypatch, 200, {}, [json.dumps(payload).encode()])
    nodes = [NodeWithScore(node=TextNode(text="sample"))]
    with pytest.raises(RuntimeError, match="reranking") as exc:
        model.postprocess_nodes(nodes, query_bundle=QueryBundle("question"))
    assert stream.closed and "private fixture detail" not in str(exc.value)


def test_active_generation_counts_attempts_and_limits_service_deadline(monkeypatch):
    from unittest.mock import Mock
    from app.security.generation import current_generation
    from app.security.generation_limits import GenerationExpired

    stream, requests = mock_reply(monkeypatch, 200, {}, [0.15, b"{}"])
    generation = Mock()
    generation.before_outbound.return_value = 0.04
    scope = current_generation.set(generation)
    try:
        with pytest.raises(TimeoutError):
            service_http.post_service_json(
                ORIGIN, {}, allowed_origins=[ORIGIN], seconds=10
            )
        assert stream.closed and len(requests) == 1
        generation.before_outbound.assert_called_once_with()
        generation.before_outbound.side_effect = GenerationExpired("Generation ended")
        with pytest.raises(GenerationExpired):
            service_http.post_service_json(
                ORIGIN, {}, allowed_origins=[ORIGIN], seconds=10
            )
        assert len(requests) == 1
    finally:
        current_generation.reset(scope)
