from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from pydantic import SecretStr

from app.evaluation import evals


@pytest.mark.parametrize("phase", ["answer", "score"])
def test_worker_records_only_a_fixed_failure_message(monkeypatch, caplog, phase):
    from app.models.evaluation_task import EVALUATION_FAILURE
    from app.tasks import evaluate as worker

    marker = "private evaluation fixture"
    item = SimpleNamespace(
        id=41,
        status=worker.EvaluationStatus.NOT_START,
        query=marker,
        reference=marker,
        response=None if phase == "answer" else marker,
        chat_engine="default",
    )
    session = MagicMock()
    session.return_value.__enter__.return_value.get.return_value = item
    monkeypatch.setattr(worker, "Session", session)
    monkeypatch.setattr(
        worker.settings, "EVALUATION_OPENAI_API_KEY", SecretStr("test-only")
    )
    failing = Mock(side_effect=RuntimeError(marker))
    monkeypatch.setattr(
        worker,
        "generate_answer_by_autoflow" if phase == "answer" else "evaluate",
        failing,
    )
    with caplog.at_level("DEBUG", logger=worker.logger.name):
        worker.add_evaluation_task_item.run(item.id)
    failing.assert_called_once()
    assert item.status == worker.EvaluationStatus.ERROR
    assert item.error_msg == EVALUATION_FAILURE
    assert marker not in caplog.text
    session.return_value.__enter__.return_value.merge.assert_called_once_with(item)


@pytest.fixture
def offline_scores(monkeypatch):
    async def factual_score(self, sample, callbacks):
        return 0.75

    async def similarity_score(self, sample, callbacks):
        return 0.5

    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    monkeypatch.setattr(evals.FactualCorrectness, "_single_turn_ascore", factual_score)
    monkeypatch.setattr(
        evals.SemanticSimilarity, "_single_turn_ascore", similarity_score
    )


@pytest.mark.asyncio
async def test_worker_persists_scores_from_the_ragas_executor(
    monkeypatch, offline_scores
):
    from app.tasks import evaluate as worker

    monkeypatch.setattr(
        worker.settings, "EVALUATION_OPENAI_API_KEY", SecretStr("test-only")
    )
    session = MagicMock()
    monkeypatch.setattr(worker, "Session", session)
    item = SimpleNamespace(
        id=1, query="Question", reference="Answer", response="Answer"
    )

    worker.evaluate_task(item)

    assert item.status == worker.EvaluationStatus.DONE
    assert item.factual_correctness == 0.75
    assert item.semantic_similarity == 0.5
    transaction = session.return_value.__enter__.return_value
    transaction.merge.assert_called_once_with(item)
    transaction.commit.assert_called_once_with()


def test_csv_evaluation_keeps_metric_and_input_columns(
    tmp_path, monkeypatch, offline_scores
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    source = tmp_path / "questions.csv"
    source.write_text("query,reference,topic\nQuestion,Answer,documentation\n")
    runner = evals.Evaluation.__new__(evals.Evaluation)
    runner.run_name = "fixture"
    monkeypatch.setattr(
        runner, "_generate_answer_by_tidb_ai", lambda _: ("Answer", None)
    )

    runner.runeval_dataset(str(source))

    result = evals.pd.read_csv(tmp_path / "results_fixture.csv")
    assert result[["factual_correctness", "semantic_similarity", "topic"]].to_dict(
        "records"
    ) == [
        {
            "factual_correctness": 0.75,
            "semantic_similarity": 0.5,
            "topic": "documentation",
        }
    ]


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
