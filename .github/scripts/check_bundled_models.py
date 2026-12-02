"""Run inside the model image, with the container network disabled."""

import json
import os
import secrets
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if os.geteuid() == 0:
    raise RuntimeError("The model service must run as an unprivileged user")

base = "http://127.0.0.1:5001/api/v1"
token = secrets.token_urlsafe(32)
server = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "5001",
    ],
    env={**os.environ, "SIDECAR_AUTH_TOKEN": token},
)


def post(endpoint, payload, *, authenticated=True):
    headers = {"Content-Type": "application/json"}
    if authenticated:
        headers["Authorization"] = "Bearer " + token
    request = Request(
        base + endpoint,
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)


try:
    for attempt in range(60):
        if server.poll() is not None:
            raise RuntimeError("Model service exited before readiness")
        try:
            with urlopen(base + "/healthz", timeout=2) as response:
                if response.status == 200:
                    break
        except URLError:
            time.sleep(1)
    else:
        raise RuntimeError("Model service did not become ready")

    for endpoint, payload in [
        ("/embedding", {"sentences": ["hello"]}),
        ("/reranker", {"query": "hello", "passages": ["world"]}),
    ]:
        try:
            post(endpoint, payload, authenticated=False)
        except HTTPError as error:
            assert error.code == 401
        else:
            raise AssertionError("Inference accepted an unauthenticated request")
        try:
            post(endpoint, dict(payload, model="sample/unlisted-model"))
        except HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError("Unlisted model was accepted")

    embedded = post(
        "/embedding", {"sentences": ["TiDB is a distributed SQL database."]}
    )
    assert embedded["model"] == "BAAI/bge-m3"
    assert len(embedded["embeddings"]) == 1 and len(embedded["embeddings"][0]) == 1024

    ranked = post(
        "/reranker",
        {
            "query": "What is TiDB?",
            "passages": ["TiDB is a distributed SQL database.", "A banana is a fruit."],
        },
    )
    assert ranked["model"] == "BAAI/bge-reranker-v2-m3"
    assert len(ranked["scores"]) == 2 and ranked["scores"][0] > ranked["scores"][1]
finally:
    server.terminate()
    server.wait(timeout=30)
