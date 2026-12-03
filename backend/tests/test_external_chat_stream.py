import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest

from app.core.config import settings
from app.rag.chat import external_stream as stream


@contextmanager
def engine(body=b"", *, status=200, headers=None, delay=0, pause_after=None):
    requests = []
    resume = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            time.sleep(delay)
            self.send_response(status)
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            try:
                if pause_after is not None:
                    self.wfile.write(body[:pause_after])
                    self.wfile.flush()
                    resume.wait(2)
                    self.wfile.write(body[pause_after:])
                else:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        origin = f"http://127.0.0.1:{server.server_port}"
        with patch.object(settings, "EXTERNAL_ENGINE_ALLOWED_ORIGINS", [origin]):
            yield origin + "/answer", requests, resume
    finally:
        resume.set()
        server.shutdown()
        server.server_close()
        thread.join()


def test_answer_streams_live_across_worker_threads_and_only_returns_typed_text_and_task_ids():
    task_id = str(uuid4())
    first = b'0:"first"\n'
    body = (
        first
        + (
            '2:[{"message":"upstream bookkeeping"}]\n'
            '9:{"toolName":"fixture"}\n'
            '8:[{"state":{"display":"fixture"},"task_id":"' + task_id + '"}]\n'
            '0:"line one\\nline two"'
        ).encode()
    )
    with engine(body, pause_after=len(first)) as (url, calls, resume):
        with (
            ThreadPoolExecutor(1) as first_thread,
            ThreadPoolExecutor(1) as second_thread,
        ):
            parts = stream.external_answer_parts(url, {"goal": "fixture"})
            assert first_thread.submit(next, parts).result(timeout=2).text == "first"
            resume.set()
            assert second_thread.submit(list, parts).result(timeout=3) == [
                stream.ExternalPart(task_id=task_id),
                stream.ExternalPart(text="line one\nline two"),
            ]
    assert calls == [{"goal": "fixture"}]


@pytest.mark.parametrize(
    ("field", "limit", "body"),
    [
        ("MAX_RESPONSE_BYTES", 12, b'0:"short"\n0:"text"\n'),
        ("MAX_LINE_BYTES", 8, b'0:"longer"\n'),
        ("MAX_FRAMES", 1, b'0:"one"\n0:"two"'),
    ],
)
def test_response_budgets_apply_even_to_unterminated_lines(
    monkeypatch, field, limit, body
):
    monkeypatch.setattr(stream, field, limit)
    with engine(body) as (url, _, _):
        with pytest.raises(ValueError):
            list(stream.external_answer_parts(url, {}))


def test_request_budget_is_checked_before_connecting(monkeypatch):
    monkeypatch.setattr(stream, "MAX_REQUEST_BYTES", 6)
    with engine() as (url, calls, _):
        with pytest.raises(ValueError, match="request is too large"):
            list(stream.external_answer_parts(url, {"goal": "sample"}))
        assert calls == []


def test_absolute_deadline_applies_to_headers_and_partial_frames(monkeypatch):
    monkeypatch.setattr(stream, "MAX_SECONDS", 0.25)
    for delay, pause in ((0.7, None), (0, 3)):
        with engine(b'0:"one"\n', delay=delay, pause_after=pause) as (url, _, _):
            with pytest.raises(TimeoutError):
                list(stream.external_answer_parts(url, {}))


@pytest.mark.parametrize(
    ("status", "headers", "error"),
    [
        (302, {"Location": "/other"}, httpx.HTTPStatusError),
        (500, {}, httpx.HTTPStatusError),
        (200, {"Content-Encoding": "gzip"}, ValueError),
        (200, {"Content-Length": str(stream.MAX_RESPONSE_BYTES + 1)}, ValueError),
    ],
)
def test_invalid_response_is_closed_without_following_redirects(status, headers, error):
    with engine(status=status, headers=headers) as (url, calls, _):
        with pytest.raises(error):
            list(stream.external_answer_parts(url, {}))
        assert len(calls) == 1


def test_invalid_task_reference_is_ignored_and_provider_diagnostics_stay_private():
    assert stream.parse_part(b'8:[{"task_id":"not a task reference"}]') is None
    assert stream.parse_part(b'0:""') == stream.ExternalPart()
    with pytest.raises(ValueError, match="Invalid external answer"):
        stream.parse_part(b'0:{"text":"not a string"}')
    with pytest.raises(ValueError, match="^External engine reported an error$"):
        stream.parse_part(b'3:"private engine details"')


def test_generator_close_does_not_wait_for_the_rest_of_the_response():
    body = b'0:"answer"\n'
    with engine(body + b'0:"later"\n', pause_after=len(body)) as (url, _, _):
        answer = stream.external_answer_parts(url, {})
        assert next(answer).text == "answer"
        answer.close()


def test_external_chat_persists_the_answer_and_emits_only_application_events(
    monkeypatch,
):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from app.rag.chat import chat_flow
    from app.rag.chat.stream_protocol import ChatEvent
    from app.rag.types import ChatEventType

    task_id = str(uuid4())
    body = (
        '2:[{"control":"upstream"}]\n8:[{"task_id":"'
        + task_id
        + '","state":{"display":"external"}}]\n0:"the answer"\n'
    ).encode()
    flow = chat_flow.ChatFlow.__new__(chat_flow.ChatFlow)
    user_message = SimpleNamespace(id=uuid4())
    answer_message = SimpleNamespace(id=uuid4())
    flow.db_chat_obj = SimpleNamespace(id=uuid4())
    flow.db_session = Mock()
    flow.user_question = "fixture"
    flow.chat_history = []
    monkeypatch.setattr(chat_flow, "langfuse_instrumentor_context", Mock())
    monkeypatch.setattr(chat_flow.settings, "ENABLE_QUESTION_CACHE", False)

    def start():
        yield ChatEvent(ChatEventType.TEXT_PART, "local start")
        return user_message, answer_message

    def goal():
        yield from ()
        return "fixture", {"Lang": "English", "task_id": "old model hint"}

    flow._chat_start = start
    flow._generate_goal = goal
    flow._post_verification = lambda *args: None
    flow._message_event = lambda *args: ChatEvent(
        ChatEventType.TEXT_PART, "local finish"
    )
    with engine(body) as (url, _, _):
        flow.engine_config = SimpleNamespace(
            clarify_question=False,
            external_engine_config=SimpleNamespace(stream_chat_api_url=url),
        )
        events = list(flow._external_chat())
    assert [part.encode("utf-8") for part in events] == [
        b'0:"local start"\n',
        b'0:"the answer"\n',
        b'0:"local finish"\n',
    ]
    assert answer_message.content == "the answer"
    assert answer_message.meta["task_id"] == task_id
    assert answer_message.trace_url == f"{url}?task_id={task_id}"
    flow.db_session.commit.assert_called_once()


def test_request_logging_omits_the_configured_path(caplog):
    import logging

    with engine(b'0:"answer"\n') as (url, _, _):
        with caplog.at_level(logging.INFO):
            assert list(
                stream.external_answer_parts(url + "/fixture-resource", {})
            ) == [stream.ExternalPart(text="answer")]
    assert "fixture-resource" not in caplog.text


def test_task_links_preserve_the_service_path_and_omit_private_endpoint_components():
    task_id = str(uuid4())
    url = "https://fixture-account@example.test/service/api/stream_execute_vm?mode=internal#config"
    assert (
        stream.task_link(url, task_id)
        == f"https://example.test/service?task_id={task_id}"
    )
    assert stream.task_link(url, None) == ""
    assert stream.task_reference(task_id.upper()) == task_id
    assert stream.task_reference("legacy non-UUID metadata") is None


def test_two_live_streams_can_be_closed_from_the_asgi_event_loop():
    async def consume(url):
        first = stream.external_answer_parts(url, {})
        second = stream.external_answer_parts(url, {})
        try:
            received = await asyncio.gather(
                asyncio.to_thread(next, first), asyncio.to_thread(next, second)
            )
            assert received == [stream.ExternalPart(text="answer")] * 2
        finally:
            first.close()
            second.close()

    body = b'0:"answer"\n'
    with engine(body + b'0:"later"\n', pause_after=len(body)) as (url, _, _):
        asyncio.run(consume(url))


def test_hidden_source_policy_omits_stored_task_references_without_changing_the_saved_record():
    from app.models import ChatMessage
    from app.rag.chat.source_visibility import message_for_reader

    reference = str(uuid4())
    message = ChatMessage(
        meta={"task_id": reference, "Lang": "English"},
        trace_url="https://engine.example.test/task",
    )
    reader = message_for_reader(message, False)
    assert reader.meta == {}
    assert message.meta["Lang"] == "English"
    assert reader.trace_url is None
    assert message_for_reader(message, True).meta["task_id"] == reference


def test_stream_enforces_registered_origin_and_shares_the_active_generation_allowance(
    monkeypatch,
):
    from unittest.mock import Mock
    from app.security.provider_config import ProviderConfigurationError

    with engine(b'0:"answer"\n') as (url, calls, _):
        scope = Mock()
        scope.before_outbound.return_value = 3
        token = stream.current_generation.set(scope)
        try:
            assert list(stream.external_answer_parts(url, {})) == [
                stream.ExternalPart(text="answer")
            ]
            scope.before_outbound.assert_called_once()
            assert scope.check.called
            monkeypatch.setattr(settings, "EXTERNAL_ENGINE_ALLOWED_ORIGINS", [])
            with pytest.raises(ProviderConfigurationError):
                list(stream.external_answer_parts(url, {}))
            scope.before_outbound.assert_called_once()
            assert len(calls) == 1
        finally:
            stream.current_generation.reset(token)


def test_revoked_generation_stops_a_live_external_stream_before_another_part():
    from unittest.mock import Mock
    from app.security.generation_limits import GenerationExpired

    first = b'0:"first"\n'
    with engine(first + b'0:"second"\n', pause_after=len(first)) as (url, _, _):
        scope = Mock()
        scope.before_outbound.return_value = 2
        token = stream.current_generation.set(scope)
        answer = stream.external_answer_parts(url, {})
        try:
            assert next(answer) == stream.ExternalPart(text="first")
            scope.check.side_effect = GenerationExpired("Stopped")
            with pytest.raises(GenerationExpired):
                next(answer)
        finally:
            answer.close()
            stream.current_generation.reset(token)
