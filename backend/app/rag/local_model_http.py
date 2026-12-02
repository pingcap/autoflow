"""Send the deployment credential only to its configured inference endpoints."""

from ipaddress import ip_address
import re
from urllib.parse import urlsplit

import httpx

from app.core.config import settings
from local_embedding_reranker.limits import inference_batches


def local_model_endpoint(operation: str) -> str:
    origin = settings.LOCAL_MODEL_SERVICE_ORIGIN.removesuffix("/")
    return f"{origin}/api/v1/{operation}"


def local_model_batches(url, operation, texts, *, query=""):
    if url == local_model_endpoint(operation):
        yield from inference_batches(texts, query=query)
    elif texts:
        yield texts


def batch_results(response, field, count):
    values = response.get(field)
    if not isinstance(values, list) or len(values) != count:
        raise RuntimeError("Local model returned an unexpected result count")
    return values


def local_model_headers(url: str, operation: str) -> dict[str, str]:
    if url != local_model_endpoint(operation):
        # Other Local-provider registrations retain their own, unauthenticated transport.
        return {}
    origin = settings.LOCAL_MODEL_SERVICE_ORIGIN.removesuffix("/")
    parsed = urlsplit(origin)
    host = parsed.hostname
    if (
        not host
        or not origin.isascii()
        or not origin.isprintable()
        or "\\" in origin
        or " " in origin
        or "@" in parsed.netloc
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("LOCAL_MODEL_SERVICE_ORIGIN must be a service origin")
    if parsed.scheme != "https":
        try:
            private_transport = ip_address(host).is_loopback
        except ValueError:
            private_transport = host in {"localhost", "local-embedding-reranker"}
        if parsed.scheme != "http" or not private_transport:
            raise ValueError("Use HTTPS for a remote local model service")
    secret = settings.SIDECAR_AUTH_TOKEN
    if not secret or not re.fullmatch(
        r"[A-Za-z0-9._~+/-]{32,128}={0,2}", secret.get_secret_value()
    ):
        raise ValueError("Set a valid SIDECAR_AUTH_TOKEN for the local model service")
    return {"Authorization": "Bearer " + secret.get_secret_value()}


def post_local_model(url: str, operation: str, payload: dict) -> dict:
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=180) as client:
        response = client.post(
            url, headers=local_model_headers(url, operation), json=payload
        )
        response.raise_for_status()
        return response.json()


async def apost_local_model(url: str, operation: str, payload: dict) -> dict:
    async with httpx.AsyncClient(
        trust_env=False, follow_redirects=False, timeout=180
    ) as client:
        response = await client.post(
            url, headers=local_model_headers(url, operation), json=payload
        )
        response.raise_for_status()
        return response.json()
