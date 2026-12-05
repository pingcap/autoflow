import logging
import sys
from types import SimpleNamespace

import pytest

from app.logger import PASSWORD_LOGIN_EVENT, RequestDiagnosticFormatter
from app.api.admin_routes.llm import routes as llms
from app.api.admin_routes.embedding_model import routes as embeddings
from app.api.admin_routes.reranker_model import routes as rerankers


def formatted(name, msg, args=(), exc_info=None):
    record = logging.LogRecord(name, logging.WARNING, __file__, 12, msg, args, exc_info)
    return RequestDiagnosticFormatter("%(levelname)s %(name)s %(message)s").format(
        record
    )


@pytest.mark.parametrize(
    "sender, args",
    [
        ("app.example", (204, "a" * 64, "b" * 64)),
        ("app.security.login_limits", (200, "person@example.org", "b" * 64)),
        ("app.security.login_limits", (200, "a" * 64, "192.0.2.1")),
        ("app.security.login_limits", (200, "a" * 64 + "\n", "b" * 64)),
        ("app.security.login_limits", (True, "a" * 64, "b" * 64)),
        ("app.security.login_limits", (600, "a" * 64, "b" * 64)),
        ("app.security.login_limits", (200,)),
    ],
)
def test_login_formatter_rejects_unreviewed_fields(sender, args):
    assert formatted(sender, PASSWORD_LOGIN_EVENT, args).endswith(
        "Application diagnostic"
    )


def test_model_verification_exposes_only_known_stages_and_error_types():
    template = "Model test failed (%s, %s)"
    for stage, error, expected in [
        ("llm", "AuthenticationError", "Model test failed (llm, AuthenticationError)"),
        (
            "configuration",
            "ProviderConfigurationError",
            "Model test failed (configuration, ProviderConfigurationError)",
        ),
        ("dspy", "FixturePrivate", "Model test failed (dspy, OtherError)"),
        ("llm", object(), "Model test failed (llm, OtherError)"),
        ("fixture-stage", "AuthenticationError", "Application diagnostic"),
    ]:
        assert (
            formatted("api_server", template, (stage, error))
            == "WARNING api_server " + expected
        )
    assert formatted("app.example", template, ("llm", "AuthenticationError")).endswith(
        "Application diagnostic"
    )


def test_rejected_model_verification_retains_its_category(monkeypatch, caplog):
    from unittest.mock import Mock
    import httpx
    from openai import AuthenticationError

    response = httpx.Response(
        401, request=httpx.Request("POST", "https://example.invalid")
    )
    rejection = AuthenticationError(
        "private fixture response", response=response, body=None
    )
    model = Mock()
    model.chat.side_effect = rejection
    monkeypatch.setattr(llms, "resolve_llm", lambda **kwargs: model)
    caplog.set_level(logging.INFO, logger=llms.logger.name)
    result = llms.test_llm(
        SimpleNamespace(
            provider="openai", model="fixture", config={}, credentials="private fixture"
        ),
        object(),
    )
    assert result.success is False
    records = [record for record in caplog.records if record.name == llms.logger.name]
    formatter = RequestDiagnosticFormatter("%(message)s")
    assert [formatter.format(record) for record in records] == [
        "Model test failed (llm, AuthenticationError)"
    ]


def test_access_event_preserves_method_and_status():
    args = ("fixture-peer", "POST", "/fixture?question=fixture-text", "1.1", 200)
    assert (
        formatted("uvicorn.access", '%s - "%s %s HTTP/%s" %d', args)
        == "WARNING uvicorn.access POST status=200"
    )
    assert (
        formatted("uvicorn.access", "fixture-text")
        == "WARNING uvicorn.access HTTP status=unknown"
    )


@pytest.mark.parametrize(
    "name",
    ["httpx", "httpcore.http11", "sqlalchemy.engine.Engine", "openai._base_client"],
)
def test_transport_message_omits_request_and_driver_arguments(name):
    assert (
        formatted(name, "operation %r", ({"question": "fixture-text"},))
        == f"WARNING {name} Transport diagnostic"
    )


def test_exception_and_cached_traceback_omit_values_but_preserve_error_category():
    try:
        raise ValueError("fixture-detail")
    except ValueError:
        assert (
            formatted(
                "app.example", "failed with fixture-text", exc_info=sys.exc_info()
            )
            == "WARNING app.example Operation failed (ValueError)"
        )
    assert (
        formatted("app.example", "Found %d results", (2,))
        == "WARNING app.example Found 2 results"
    )


@pytest.mark.parametrize("role", ["worker-default", "worker-evaluation"])
def test_local_celery_worker_reports_its_role_without_host(role, monkeypatch):
    monkeypatch.setattr("app.logger.gethostname", lambda: "fixture-host")
    name = "celery.apps.worker"
    args = (f"{role}@fixture-host",)
    assert formatted(name, "%s ready.", args) == f"WARNING {name} {role}@<local> ready."
    assert formatted("app.example", "%s ready.", args).endswith(
        "Application diagnostic"
    )


def test_celery_readiness_omits_unrecognized_nodes_and_arguments(monkeypatch):
    monkeypatch.setattr("app.logger.gethostname", lambda: "fixture-host")

    class Unrenderable:
        def __str__(self):
            raise AssertionError("unexpected worker name was rendered")

    for args in (
        ("worker-default@other-host",),
        ("other-role@fixture-host",),
        (Unrenderable(),),
        (),
    ):
        assert formatted("celery.apps.worker", "%s ready.", args) == (
            "WARNING celery.apps.worker Worker ready."
        )


def test_ordinary_records_do_not_render_private_messages_or_unknown_arguments():
    class Unrenderable:
        def __str__(self):
            raise AssertionError("an unreviewed value was rendered")

    for msg, args in (
        ("question and answer from fixture@example.org", ()),
        ("provider response: %s", (Unrenderable(),)),
        ("%(feedback)s", ({"feedback": "private fixture"},)),
        (Unrenderable(), ()),
        ("Found %d results", ("private fixture",)),
        ("Found %d results", (True,)),
    ):
        assert formatted("app.example", msg, args) == (
            "WARNING app.example Application diagnostic"
        )
    assert formatted("app.example", "Model test failed (%s)", (Unrenderable(),)) == (
        "WARNING app.example Model test failed"
    )
    assert formatted("app.example", "Evaluation attempt %d of %d failed", (1, 3)) == (
        "WARNING app.example Evaluation attempt 1 of 3 failed"
    )
    assert formatted("app.example", "Saved evaluation results") == (
        "WARNING app.example Saved evaluation results"
    )


@pytest.mark.parametrize(
    ("module", "resolver", "method"),
    [
        (llms, "resolve_llm", llms.test_llm),
        (embeddings, "resolve_embed_model", embeddings.test_embedding_model),
        (rerankers, "resolve_reranker", rerankers.test_reranker_model),
    ],
)
def test_model_test_errors_keep_provider_diagnostics_private(
    module, resolver, method, monkeypatch, caplog
):
    def unavailable(**kwargs):
        raise ValueError("fixture-private-response")

    monkeypatch.setattr(module, resolver, unavailable)
    model = SimpleNamespace(
        provider="bedrock",
        model="fixture",
        credentials={},
        config={},
        top_n=3,
        vector_dimension=8,
    )
    if module is embeddings:
        result = method(user=None, create=model)
    elif module is llms:
        result = method(user=None, db_llm=model)
    else:
        result = method(user=None, db_reranker_model=model)
    assert result.success is False
    assert "Check the endpoint" in result.error
    assert "fixture-private-response" not in result.error + caplog.text


def test_chat_goal_fallback_keeps_question_and_provider_text_out_of_logs(
    monkeypatch, caplog
):
    from app.rag.chat import chat_flow

    flow = chat_flow.ChatFlow.__new__(chat_flow.ChatFlow)
    flow.user_question = "fixture-private-question"
    flow.chat_history = []
    flow.engine_config = SimpleNamespace(
        llm=SimpleNamespace(generate_goal_prompt="fixture")
    )

    def unavailable(**kwargs):
        raise ValueError("fixture-private-response")

    flow._refine_user_question = unavailable
    monkeypatch.setattr(
        chat_flow, "parse_goal_response_format", lambda goal: (goal, {})
    )
    with (
        caplog.at_level(logging.DEBUG, logger=chat_flow.__name__),
        pytest.raises(StopIteration) as result,
    ):
        next(flow._generate_goal())
    assert result.value.value == (flow.user_question, {})
    assert "Question refinement failed (ValueError)" in caplog.text
    assert "Parsed the response format" in caplog.text
    assert "fixture-private" not in caplog.text
