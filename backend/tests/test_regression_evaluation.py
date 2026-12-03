from concurrent.futures import ThreadPoolExecutor
from threading import Event
from stat import S_IMODE
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from sqlmodel import Session, create_engine
from app.models import User, EvaluationTask, EvaluationTaskItem, EvaluationStatus

import pytest
from pydantic import SecretStr

from app.evaluation import evals


@pytest.fixture
def worker_db(tmp_path, monkeypatch):
    from app.tasks import evaluate as worker

    engine = create_engine(f"sqlite:///{tmp_path / 'evaluations.db'}")
    with engine.begin() as connection:
        for table in (User, EvaluationTask, EvaluationTaskItem):
            table.__table__.create(connection)
    owner_id = uuid4()
    with Session(engine) as session:
        session.add(
            User(id=owner_id, email="owner@example.test", hashed_password="fixture")
        )
        session.add(EvaluationTask(id=1, name="fixture", user_id=owner_id))
        session.add(
            EvaluationTaskItem(
                id=1,
                evaluation_task_id=1,
                status=EvaluationStatus.NOT_START,
                query="Question",
                reference="Answer",
                chat_engine="default",
            )
        )
        session.commit()
    monkeypatch.setattr(worker, "engine", engine)
    monkeypatch.setattr(worker, "wait_fixed", lambda _: 0)
    yield engine, SimpleNamespace(id=owner_id)
    engine.dispose()


@pytest.mark.parametrize("phase", ["answer", "score"])
def test_worker_records_only_a_fixed_failure_message(
    worker_db, monkeypatch, caplog, phase
):
    from app.models.evaluation_task import EVALUATION_FAILURE
    from app.tasks import evaluate as worker

    engine, _ = worker_db
    marker = "private evaluation fixture"
    monkeypatch.setattr(
        worker, "generate_answer_by_autoflow", Mock(return_value=("Answer", []))
    )
    failing = Mock(side_effect=RuntimeError(marker))
    monkeypatch.setattr(
        worker,
        "generate_answer_by_autoflow" if phase == "answer" else "evaluate_task",
        failing,
    )
    with caplog.at_level("DEBUG", logger=worker.logger.name):
        worker.add_evaluation_task_item.run(1)
    assert failing.call_count == (2 if phase == "answer" else 1)
    with Session(engine) as session:
        item = session.get(EvaluationTaskItem, 1)
        assert item.status == EvaluationStatus.ERROR
        assert item.error_msg == EVALUATION_FAILURE
        assert item.worker_task_id is None
    assert marker not in caplog.text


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
    worker_db, monkeypatch, offline_scores
):
    from app.tasks import evaluate as worker

    engine, _ = worker_db
    monkeypatch.setattr(
        worker.settings, "EVALUATION_OPENAI_API_KEY", SecretStr("test-only")
    )
    provider = Mock(return_value=("Answer", []))
    monkeypatch.setattr(worker, "generate_answer_by_autoflow", provider)
    worker.add_evaluation_task_item.run(1)
    worker.add_evaluation_task_item.run(1)
    provider.assert_called_once()
    with Session(engine) as session:
        item = session.get(EvaluationTaskItem, 1)
        assert item.status == EvaluationStatus.DONE and item.worker_task_id is None
        assert item.factual_correctness == 0.75
        assert item.semantic_similarity == 0.5


@pytest.mark.parametrize("phase", ["before", "answer", "retry", "score", "score_error"])
def test_cancelled_work_cannot_publish_or_start_the_next_phase(
    worker_db, monkeypatch, phase
):
    from app.api.admin_routes.evaluation.evaluation_task import cancel_evaluation_task
    from app.tasks import evaluate as worker

    engine, owner = worker_db

    def cancel():
        with Session(engine) as session:
            assert cancel_evaluation_task(1, session, owner)

    def answer(*args):
        if phase in ("answer", "retry"):
            cancel()
        if phase == "retry":
            raise ValueError("unavailable")
        return "Answer", []

    def score(item):
        cancel()
        if phase == "score_error":
            raise ValueError("unavailable")
        return 0.5, 0.75

    answer_mock, score_mock = Mock(side_effect=answer), Mock(side_effect=score)
    monkeypatch.setattr(worker, "generate_answer_by_autoflow", answer_mock)
    monkeypatch.setattr(worker, "evaluate_task", score_mock)
    if phase == "before":
        cancel()
    worker.add_evaluation_task_item.run(1)
    assert answer_mock.call_count == (0 if phase == "before" else 1)
    assert score_mock.call_count == (1 if phase.startswith("score") else 0)
    with Session(engine) as session:
        item = session.get(EvaluationTaskItem, 1)
        assert item.status == EvaluationStatus.CANCEL and item.worker_task_id is None
        assert item.semantic_similarity is None and item.error_msg is None


@pytest.mark.parametrize("delivery_retry", ["broker", "database"])
def test_duplicate_deliveries_and_worker_loss_do_not_repeat_provider_calls(
    worker_db, monkeypatch, delivery_retry
):
    from app.tasks import evaluate as worker

    engine, _ = worker_db
    task = worker.add_evaluation_task_item

    def deliver(task_id, redelivered, retries=0):
        task.push_request(
            id=task_id, delivery_info={"redelivered": redelivered}, retries=retries
        )
        try:
            task.run(1)
        finally:
            task.pop_request()

    def answer(*args):
        with Session(engine) as session:
            item = session.get(EvaluationTaskItem, 1)
            assert item.status == EvaluationStatus.EVALUATING
            assert "worker_task_id" not in item.model_dump()
        deliver("other-task", False)
        deliver("other-task", True)
        deliver(
            "original-task",
            delivery_retry == "broker",
            retries=int(delivery_retry == "database"),
        )
        return "Answer", []

    answer_mock, score_mock = Mock(side_effect=answer), Mock()
    monkeypatch.setattr(worker, "generate_answer_by_autoflow", answer_mock)
    monkeypatch.setattr(worker, "evaluate_task", score_mock)
    deliver("original-task", False)
    deliver("original-task", True)
    answer_mock.assert_called_once()
    score_mock.assert_not_called()
    with Session(engine) as session:
        item = session.get(EvaluationTaskItem, 1)
        assert item.status == EvaluationStatus.ERROR
        assert item.response is None and item.worker_task_id is None


@pytest.mark.parametrize("status", [EvaluationStatus.DONE, EvaluationStatus.ERROR])
def test_cancel_preserves_terminal_items(worker_db, status):
    from app.api.admin_routes.evaluation.evaluation_task import cancel_evaluation_task

    engine, owner = worker_db
    with Session(engine) as session:
        item = session.get(EvaluationTaskItem, 1)
        item.status = status
        session.commit()
        assert cancel_evaluation_task(1, session, owner)
        assert session.get(EvaluationTaskItem, 1).status == status


def test_concurrent_deliveries_start_only_one_provider_call(worker_db, monkeypatch):
    from app.tasks import evaluate as worker

    engine, _ = worker_db
    started, release = Event(), Event()

    def answer(*args):
        started.set()
        assert release.wait(10)
        return "Answer", []

    generate = Mock(side_effect=answer)
    score = Mock(return_value=(0.75, 0.5))
    monkeypatch.setattr(worker, "generate_answer_by_autoflow", generate)
    monkeypatch.setattr(worker, "evaluate_task", score)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(worker.add_evaluation_task_item.run, 1)
        try:
            assert started.wait(10)
            pool.submit(worker.add_evaluation_task_item.run, 1).result(timeout=10)
        finally:
            release.set()
        first.result(timeout=10)
    generate.assert_called_once()
    score.assert_called_once()
    with Session(engine) as session:
        assert session.get(EvaluationTaskItem, 1).status == EvaluationStatus.DONE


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

    for name in ("results_fixture.csv", "checkpoint.json"):
        assert S_IMODE((tmp_path / name).stat().st_mode) == 0o600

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


def test_csv_failures_resume_without_writing_query_or_provider_text(
    tmp_path, monkeypatch, caplog, capsys
):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "questions.csv"
    source.write_text("query,reference\nold fixture,example\nnew fixture,example\n")
    caplog.set_level("DEBUG", logger=evals.logger.name)
    monkeypatch.setattr(evals.logger, "handlers", [caplog.handler])
    errors = tmp_path / "eval_error.csv"
    errors.write_text("query,error_message\nold fixture,old detail\n")
    errors.chmod(0o644)
    runner = evals.Evaluation.__new__(evals.Evaluation)
    answer = Mock(side_effect=RuntimeError("provider detail"))
    monkeypatch.setattr(runner, "_generate_answer_by_tidb_ai", answer)

    runner.runeval_dataset(str(source))
    runner.runeval_dataset(str(source))

    answer.assert_called_once_with([{"role": "user", "content": "new fixture"}])
    assert S_IMODE(errors.stat().st_mode) == 0o600
    table = evals.pd.read_csv(errors)
    assert list(table.columns) == ["query_fingerprint"]
    assert len(set(table["query_fingerprint"])) == 2
    captured = capsys.readouterr()
    for value in ("old fixture", "new fixture", "old detail", "provider detail"):
        assert (
            value not in captured.out + captured.err + caplog.text + errors.read_text()
        )
    assert "Evaluation answer unavailable" in caplog.text


def test_csv_missing_scoped_key_does_not_mark_rows_as_failed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evals.settings, "TIDB_AI_API_KEY", None)
    source = tmp_path / "questions.csv"
    source.write_text("query,reference\nQuestion,Answer\n")
    runner = evals.Evaluation.__new__(evals.Evaluation)
    runner.tidb_ai_chat_engine = "example"
    post = Mock()
    monkeypatch.setattr(evals.requests, "post", post)
    with pytest.raises(evals.EvaluationConfigurationError):
        runner.runeval_dataset(str(source))
    post.assert_not_called()
    assert list(tmp_path.iterdir()) == [source]


def test_interrupted_report_preserves_previous_contents(tmp_path):
    target = tmp_path / "checkpoint.json"
    with evals.private_report(target) as report:
        report.write("complete")
    with pytest.raises(OSError):
        with evals.private_report(target) as report:
            assert S_IMODE(evals.os.fstat(report.fileno()).st_mode) == 0o600
            report.write("partial")
            raise OSError("interrupted")
    assert target.read_text() == "complete"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.asyncio
async def test_language_evaluation_omits_query_and_answer_from_debug_logs(caplog):
    from app.evaluation.evaluators import LanguageEvaluator

    llm = Mock()
    llm.apredict = AsyncMock(return_value='{"passing": true}')
    scorer = LanguageEvaluator(llm=llm)
    with caplog.at_level("DEBUG"):
        result = await scorer.aevaluate(
            query="private question", response="private answer"
        )
    assert result.passing
    assert result.query == "private question" and result.response == "private answer"
    assert "private question" not in caplog.text and "private answer" not in caplog.text


def test_rag_evaluator_retries_without_printing_provider_details(
    monkeypatch, caplog, capsys
):
    from app.evaluation.evaluators import e2e_rag_evaluator as rag

    caplog.set_level("DEBUG", logger=rag.logger.name)
    monkeypatch.setattr(rag.logger, "handlers", [caplog.handler])
    runner = rag.E2ERagEvaluator.__new__(rag.E2ERagEvaluator)
    for metric in (
        "_contextual_precision",
        "_contextual_recall",
        "_contextual_relevancy",
        "_answer_relevancy",
        "_faithfulness",
    ):
        setattr(runner, metric, Mock())
    score = Mock(side_effect=[ValueError("private provider detail"), []])
    monkeypatch.setattr(rag, "evaluate", score)
    monkeypatch.setattr(rag.time, "sleep", Mock())
    assert (
        runner.evaluate(query="question", response="answer", contexts=["context"]) == {}
    )
    assert score.call_count == 2
    captured = capsys.readouterr()
    assert "Evaluation attempt 1 of 3 failed" in caplog.text
    assert "private provider detail" not in captured.out + captured.err + caplog.text


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_regression_runner_uses_the_requested_provider_and_dataset(
    provider, monkeypatch
):
    monkeypatch.setattr(
        evals.settings, "TIDB_AI_CHAT_ENDPOINT", "http://127.0.0.1/chat"
    )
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
    post.return_value.status_code = 200
    post.return_value.json.return_value = {"content": "Example", "trace": None}
    post.return_value.text = "Example"
    monkeypatch.setattr(evals.requests, "post", post)
    runner = evals.Evaluation.__new__(evals.Evaluation)
    runner.chat_endpoint = evals.evaluation_chat_endpoint(allow_remote=True)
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
        assert request.args == ("https://example.test/chat",)
        assert request.kwargs["allow_redirects"] is False
        headers = request.kwargs["headers"]
        assert headers["Authorization"] == f"Bearer {credential}"


@pytest.mark.parametrize(
    "command", ["runeval", "runeval-dataset", "generate-answer-by-tidb-ai"]
)
def test_chat_cli_without_destination_stops_before_reading_data(command, monkeypatch):
    from click.testing import CliRunner
    from main import cli

    assert (
        evals.settings.__class__.model_fields["TIDB_AI_CHAT_ENDPOINT"].default is None
    )
    monkeypatch.setattr(evals.settings, "TIDB_AI_CHAT_ENDPOINT", None)
    constructor = Mock(side_effect=AssertionError("dataset client initialized"))
    post = Mock(side_effect=AssertionError("HTTP client called"))
    monkeypatch.setattr(evals, "Langfuse", constructor)
    monkeypatch.setattr(evals.requests, "post", post)
    result = CliRunner().invoke(cli, [command])
    assert result.exit_code == 2
    assert "Set TIDB_AI_CHAT_ENDPOINT" in result.output
    with pytest.raises(ValueError, match="Set TIDB_AI_CHAT_ENDPOINT"):
        evals.Evaluation("fixture")
    constructor.assert_not_called()
    post.assert_not_called()


@pytest.mark.parametrize(
    "url", ["http://localhost:8000/chat", "http://127.0.0.1/chat", "http://[::1]/chat"]
)
def test_evaluation_accepts_explicit_loopback_destinations(url, monkeypatch):
    monkeypatch.setattr(evals.settings, "TIDB_AI_CHAT_ENDPOINT", url)
    assert evals.evaluation_chat_endpoint() == url


def test_remote_chat_destination_requires_explicit_consent(monkeypatch):
    from click.testing import CliRunner
    from main import cli

    url = "https://chat.example.test/api/v1/chats"
    monkeypatch.setattr(evals.settings, "TIDB_AI_CHAT_ENDPOINT", url)
    constructor = Mock()
    monkeypatch.setattr(evals, "Evaluation", constructor)
    command = ["generate-answer-by-tidb-ai", "--query", "fixture"]
    refused = CliRunner().invoke(cli, command)
    assert refused.exit_code == 2 and "--allow-remote-endpoint" in refused.output
    constructor.assert_not_called()
    approved = CliRunner().invoke(cli, [*command, "--allow-remote-endpoint"])
    assert approved.exit_code == 0
    assert "Evaluation chat destination: https://chat.example.test" in approved.output
    assert constructor.call_args.kwargs["allow_remote_endpoint"] is True


@pytest.mark.parametrize(
    "url",
    [
        "http://service.example.test/chat",
        "https://user@example.test/chat",
        "https://example.test/chat?q=fixture",
        "https://example.test/chat#section",
    ],
)
def test_evaluation_rejects_inappropriate_destinations(url, monkeypatch):
    monkeypatch.setattr(evals.settings, "TIDB_AI_CHAT_ENDPOINT", url)
    with pytest.raises(ValueError):
        evals.evaluation_chat_endpoint(allow_remote=True)


def test_evaluation_chat_redirects_are_refused(monkeypatch):
    monkeypatch.setattr(evals.settings, "TIDB_AI_API_KEY", SecretStr("fixture-chat"))
    post = Mock()
    post.return_value.status_code = 307
    monkeypatch.setattr(evals.requests, "post", post)
    runner = evals.Evaluation.__new__(evals.Evaluation)
    runner.chat_endpoint = "http://localhost/chat"
    runner.tidb_ai_chat_engine = "fixture"
    with pytest.raises(ValueError, match="redirect"):
        runner.generate_answer_by_tidb_ai([{"role": "user", "content": "fixture"}])
    assert post.call_count == 1 and post.call_args.kwargs["allow_redirects"] is False
