from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from app.evaluation import evals


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_regression_runner_uses_the_requested_provider_and_dataset(
    provider, monkeypatch
):
    tracking = Mock()
    tracking.get_dataset.return_value = SimpleNamespace(items=[])
    monkeypatch.setattr(evals, "Langfuse", lambda: tracking)
    openai, gemini = Mock(), Mock()
    monkeypatch.setattr(evals, "OpenAI", openai)
    monkeypatch.setattr(evals, "GoogleGenAI", gemini)
    for name in ("LanguageEvaluator", "ToxicityEvaluator", "E2ERagEvaluator"):
        monkeypatch.setattr(evals, name, Mock())
    engine = "Release Candidate"
    dataset = "Release '26"
    run = evals.Evaluation(
        dataset_name=dataset, llm_provider=provider, tidb_ai_chat_engine=engine
    )
    run.run()
    tracking.get_dataset.assert_called_once_with(dataset)
    assert run.tidb_ai_chat_engine == engine
    assert (openai.call_count, gemini.call_count) == (
        (1, 0) if provider == "openai" else (0, 1)
    )


@pytest.mark.parametrize("credential", [None, "test-only-evaluation-credential"])
def test_chat_requests_use_the_configured_credential(credential, monkeypatch):
    monkeypatch.setattr(
        evals.settings, "TIDB_AI_API_KEY", SecretStr(credential) if credential else None
    )
    monkeypatch.setattr(
        evals.settings, "TIDB_AI_CHAT_ENDPOINT", "https://example.test/chat"
    )
    post = Mock()
    post.return_value.json.return_value = {"content": "Example", "trace": None}
    post.return_value.text = "Example"
    monkeypatch.setattr(evals.requests, "post", post)
    runner = evals.Evaluation.__new__(evals.Evaluation)
    runner.tidb_ai_chat_engine = "example"
    if not credential:
        for generate in (
            runner._generate_answer_by_tidb_ai,
            runner.generate_answer_by_tidb_ai,
        ):
            with pytest.raises(evals.EvaluationConfigurationError):
                generate([])
        post.assert_not_called()
        return
    assert runner._generate_answer_by_tidb_ai([]) == ("Example", None)
    assert runner.generate_answer_by_tidb_ai([]) == "Example"
    for request in post.call_args_list:
        headers = request.kwargs["headers"]
        assert headers["Authorization"] == f"Bearer {credential}"
