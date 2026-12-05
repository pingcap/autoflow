"""Disposable loopback Redis for tests that exercise shared admission limits."""

import os
import shutil
import socket
import subprocess
import time

import pytest
from redis import Redis


@pytest.fixture(scope="module")
def redis_server(tmp_path_factory):
    binary = os.environ.get("SECURITY_REDIS_SERVER") or shutil.which("redis-server")
    if not binary:
        pytest.fail(
            "Install redis-server or set SECURITY_REDIS_SERVER to run real quota tests"
        )
    directory = tmp_path_factory.mktemp("quota-redis")
    # macOS Unix socket paths have a small length limit; an ephemeral loopback
    # port avoids coupling tests to the caller's checkout or temp directory.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [
            binary,
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--save",
            "",
            "--appendonly",
            "no",
            "--dir",
            str(directory),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = Redis(
        host="127.0.0.1",
        port=port,
        socket_timeout=1,
        socket_connect_timeout=1,
        decode_responses=True,
    )
    try:
        for _ in range(100):
            if process.poll() is not None:
                pytest.fail("Isolated Redis exited before becoming ready")
            try:
                if client.ping():
                    break
            except Exception:
                time.sleep(0.02)
        else:
            pytest.fail("Isolated Redis did not start")
        yield client
    finally:
        client.close()
        process.terminate()
        process.wait(timeout=5)
