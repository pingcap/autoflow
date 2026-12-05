"""Exercise the image entry points as their default user on an isolated network."""

import base64
from pathlib import Path
import os
import secrets
import subprocess
import sys
import uuid


def docker(*args, **kwargs):
    return subprocess.run(["docker", *args], check=True, **kwargs)


def worker_ready(log, worker):
    return log.is_file() and any(
        worker in line and line.rstrip().endswith(" ready.")
        for line in log.read_text(errors="replace").splitlines()
    )


def check(api, worker):
    environment = {
        **os.environ,
        "SECRET_KEY": secrets.token_urlsafe(48),
        "DATA_ENCRYPTION_KEY": base64.b64encode(secrets.token_bytes(32)).decode(),
        "TIDB_DATABASE": "container_check",
        "TIDB_USER": "container_check",
        "TIDB_PASSWORD": secrets.token_urlsafe(32),
        "CELERY_BROKER_URL": "memory://",
        "CELERY_RESULT_BACKEND": "cache+memory://",
    }
    volume = "autoflow-check-" + uuid.uuid4().hex
    docker("volume", "create", volume, stdout=subprocess.DEVNULL)
    try:
        options = [
            "run",
            "--rm",
            "--network",
            "none",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-v",
            volume + ":/shared/data",
        ]
        for name in (
            "SECRET_KEY",
            "DATA_ENCRYPTION_KEY",
            "TIDB_DATABASE",
            "TIDB_USER",
            "TIDB_PASSWORD",
            "CELERY_BROKER_URL",
            "CELERY_RESULT_BACKEND",
        ):
            options.extend(["-e", name])
        for image, component in [(api, "api"), (worker, "worker")]:
            mounts = []
            if component == "worker":
                config = (
                    Path(__file__).resolve().parents[2] / "backend" / "supervisord.conf"
                )
                mounts = ["-v", f"{config}:/usr/etc/supervisord.conf:ro"]
            docker(
                *options,
                *mounts,
                "-i",
                image,
                "python",
                "-",
                component,
                env=environment,
                input=Path(__file__).read_bytes(),
                timeout=150,
            )
    finally:
        docker("volume", "rm", volume, stdout=subprocess.DEVNULL)


def check_inside(component):
    import shutil
    import time
    import tempfile

    assert os.geteuid() == os.getegid() == 10001
    assert not any(shutil.which(tool) for tool in ("gcc", "cc", "uv"))
    assert not os.access("/app/app/api_server.py", os.W_OK)
    shared = Path("/shared/data/runtime-check")
    if component == "api":
        # The loopback-only smoke test uses the schema as a database-free HTTP route.
        os.environ["ENABLE_API_DOCS"] = "true"
        from app.api_server import app
        from uvicorn import Config, Server
        import asyncio

        assert not Path("/opt/playwright").exists()
        assert not shutil.which("supervisord")
        shared.write_text("created by API")

        # Only the database-backed lifespan is skipped. The actual ASGI application
        # and HTTP server bind a high port and handle an HTTP request.
        async def serve():
            server = Server(Config(app, host="127.0.0.1", port=8080, lifespan="off"))
            task = asyncio.create_task(server.serve())
            try:
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("API stopped before listening")
                    await asyncio.sleep(0.1)
                reader, writer = await asyncio.open_connection("127.0.0.1", 8080)
                writer.write(
                    b"GET /api/v1/openapi.json HTTP/1.0\r\nHost: localhost\r\n\r\n"
                )
                await writer.drain()
                assert b" 200 " in await reader.readline()
                writer.close()
                await writer.wait_closed()
            finally:
                server.should_exit = True
                await task

        asyncio.run(asyncio.wait_for(serve(), timeout=45))
    else:
        from playwright.sync_api import sync_playwright
        import psutil

        assert shared.read_text() == "created by API"
        shared.unlink()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                page = browser.new_page()
                page.set_content("<title>local import</title>")
                assert page.title() == "local import"
            finally:
                browser.close()
        log = Path(tempfile.gettempdir()) / "autoflow-worker-check.log"
        evaluation_log = Path.home() / "evaluation_worker.log"
        with (
            log.open("w") as output,
            subprocess.Popen(
                ["/usr/bin/supervisord", "-c", "/usr/etc/supervisord.conf"],
                stdout=output,
                stderr=subprocess.STDOUT,
                umask=0o077,
            ) as supervisor,
        ):
            try:
                for _ in range(300):
                    if supervisor.poll() is not None:
                        raise RuntimeError("Supervisor exited")
                    children = psutil.Process(supervisor.pid).children()
                    default_ready = worker_ready(log, "worker-default@")
                    evaluation_ready = worker_ready(
                        evaluation_log, "worker-evaluation@"
                    )
                    if (
                        default_ready
                        and evaluation_ready
                        and (Path.home() / "supervisord.pid").is_file()
                    ):
                        assert evaluation_log.stat().st_mode & 0o777 == 0o600
                        assert not worker_ready(log, "worker-evaluation@")
                        assert all(
                            child.uids().effective == 10001 for child in children
                        )
                        break
                    time.sleep(0.25)
                else:
                    raise RuntimeError(
                        f"Worker readiness timed out (default={default_ready}, evaluation={evaluation_ready})"
                    )
            finally:
                supervisor.terminate()
                supervisor.wait(timeout=30)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        check(*sys.argv[1:])
    else:
        check_inside(sys.argv[1])
