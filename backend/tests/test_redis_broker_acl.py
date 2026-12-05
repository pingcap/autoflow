"""Run with AUTOFLOW_TEST_BROKER_ACL=1 and Docker available."""

import os
from pathlib import Path
import secrets
import subprocess
import time
from unittest.mock import patch

import pytest
from celery import Celery, group
from celery.contrib.testing.worker import start_worker
from kombu import Queue
from redis import Redis
from redis.exceptions import ConnectionError, NoPermissionError


@pytest.fixture(scope="module")
def broker_url():
    if os.getenv("AUTOFLOW_TEST_BROKER_ACL") != "1":
        pytest.skip(
            "Enable the isolated Docker broker test with AUTOFLOW_TEST_BROKER_ACL=1"
        )
    script = Path(__file__).resolve().parents[2] / "docker" / "start-redis.sh"
    password = secrets.token_hex(32)
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "-d",
            "-p",
            "127.0.0.1::6379",
            "-e",
            "REDIS_PASSWORD",
            "-v",
            f"{script}:/start-redis.sh:ro",
            "--entrypoint",
            "/bin/sh",
            "redis:6.0.16",
            "/start-redis.sh",
        ],
        env={**os.environ, "REDIS_PASSWORD": password},
        text=True,
    ).strip()
    try:
        address = subprocess.check_output(
            ["docker", "port", container, "6379"], text=True
        ).strip()
        url = f"redis://:{password}@{address}/0"
        with Redis.from_url(url) as client:
            for _ in range(50):
                try:
                    if client.ping():
                        break
                except ConnectionError:
                    time.sleep(0.1)
            else:
                pytest.fail("Isolated Redis did not become ready")
        yield url
    finally:
        subprocess.run(
            ["docker", "stop", "-t", "1", container],
            check=True,
            stdout=subprocess.DEVNULL,
        )


def test_broker_identity_is_scoped_and_login_limiter_works(broker_url):
    from app.security import login_limits

    with Redis.from_url(broker_url) as client:
        with pytest.raises(NoPermissionError):
            client.get("unrelated-fixture")
        with pytest.raises(NoPermissionError):
            client.config_get("maxmemory")
        with patch.object(login_limits, "get_login_redis", return_value=client):
            login_limits.reserve_login("fixture@example.test", "127.0.0.1")


def test_generation_limiter_can_reserve_and_release_with_broker_acl(broker_url):
    from app.security.generation_limits import (
        GenerationLimiter,
        GenerationLimits,
        GenerationRateLimited,
    )

    with Redis.from_url(broker_url, decode_responses=True) as client:
        limiter = GenerationLimiter(
            client,
            "test-secret-" * 4,
            GenerationLimits(global_concurrent=1),
            namespace="acl-test",
        )
        args = dict(
            actor="user:1",
            client_ip="127.0.0.1",
            resource="fixture",
            authenticated=True,
        )
        lease = limiter.acquire(**args)
        try:
            with pytest.raises(GenerationRateLimited):
                limiter.acquire(**args)
        finally:
            lease.close()
        limiter.acquire(**args).close()


def test_worker_queues_results_control_and_restore_lock(broker_url):
    app = Celery("fixture", broker=broker_url, backend=broker_url)
    app.conf.update(
        task_queues=[Queue("default"), Queue("evaluation")],
        task_default_queue="default",
        task_acks_late=True,
    )

    @app.task
    def add(a, b):
        return a + b

    try:
        with start_worker(
            app,
            pool="solo",
            perform_ping_check=False,
            queues=["default", "evaluation"],
            shutdown_timeout=10,
        ):
            for queue, priority in (("default", 0), ("evaluation", 9)):
                result = add.apply_async((2, 3), queue=queue, priority=priority)
                assert result.get(timeout=10, disable_sync_subtasks=False) == 5
            assert app.control.ping(timeout=2)
            results = group(add.s(3, 5), add.s(4, 6)).apply_async()
            assert results.get(timeout=10, disable_sync_subtasks=False) == [8, 10]
        with Redis.from_url(broker_url) as client:
            with client.lock("unacked_mutex", timeout=10, blocking_timeout=2):
                assert client.exists("unacked_mutex")
    finally:
        app.close()
