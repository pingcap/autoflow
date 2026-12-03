import logging
import os
import subprocess
import sys
from pathlib import Path


def exercise_worker(logfile):
    from celery.contrib.testing.worker import start_worker
    from celery.result import allow_join_result
    from celery.utils.log import get_multiprocessing_logger, get_task_logger

    from app.celery import app

    task_logger = get_task_logger("app.fixture_task")

    @app.task(name="fixture.private_result")
    def evaluated(value):
        task_logger.warning("question %s", value)
        logging.getLogger("app.fixture_service").warning("answer %s", value)
        get_multiprocessing_logger().error("provider: %s", value)
        task_logger.info("Evaluation attempt %d of %d failed", 1, 3)
        return value

    with start_worker(
        app,
        queues=["default"],
        perform_ping_check=False,
        logfile=logfile,
        loglevel="INFO",
    ):
        with allow_join_result():
            assert evaluated.delay("private-worker-fixture").get(timeout=10) == (
                "private-worker-fixture"
            )


def test_worker_console_and_file_handlers_keep_task_payloads_private(tmp_path):
    # Celery installs process-wide handlers. Exercise them in a separate interpreter.
    logfile = tmp_path / "worker.log"
    child = subprocess.run(
        [sys.executable, "-m", "tests.test_worker_log_privacy", str(logfile)],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **os.environ,
            "CELERY_BROKER_URL": "memory://",
            "CELERY_RESULT_BACKEND": "cache+memory://",
        },
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    log = logfile.read_text()
    assert "private-worker-fixture" not in log + child.stdout + child.stderr
    assert "Evaluation attempt 1 of 3 failed" in log
    assert "Task received" in log
    assert "Task succeeded" in log
    for source in ("app.fixture_task", "app.fixture_service", "multiprocessing"):
        assert source in log


if __name__ == "__main__":
    exercise_worker(sys.argv[1])
