"""Bounded JSON requests to deployment-registered chat and reranking services."""

import asyncio
from ipaddress import ip_address
import json
import re

from anyio.from_thread import BlockingPortalProvider
import httpx

from app.security.crawl_http import checked_url, origin
from app.security.generation import current_generation

MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
_portal = BlockingPortalProvider()


def registered_service_url(endpoint, allowed_origins, *, local_http=False):
    url = checked_url(endpoint)
    if (
        url.fragment
        or url.query
        or origin(url) not in {origin(checked_url(item)) for item in allowed_origins}
    ):
        raise ValueError("Register the service origin and use a plain endpoint path")
    if url.scheme != "https":
        try:
            loopback = ip_address(url.host).is_loopback
        except ValueError:
            loopback = url.host == "localhost"
        if not (local_http and loopback):
            raise ValueError("Use HTTPS for a remote service")
    return url


async def _post(request, seconds, generation):
    # The deadline includes DNS, TLS, writing the request and reading the body.
    async with asyncio.timeout(seconds):
        async with httpx.AsyncHTTPTransport(trust_env=False) as transport:
            response = await transport.handle_async_request(request)
            try:
                if not response.is_success:
                    raise ValueError(f"Service returned HTTP {response.status_code}")
                if (
                    response.headers.get("content-encoding", "identity").strip().lower()
                    != "identity"
                ):
                    raise ValueError("Unsupported service response encoding")
                if int(response.headers.get("content-length", 0)) > MAX_RESPONSE_BYTES:
                    raise ValueError("Service response is too large")
                content = bytearray()
                async for chunk in response.aiter_raw():
                    if generation is not None:
                        generation.check()
                    if len(content) + len(chunk) > MAX_RESPONSE_BYTES:
                        raise ValueError("Service response is too large")
                    content.extend(chunk)
            finally:
                await response.aclose()
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from the service")
    return data


def post_service_json(
    endpoint, payload, *, allowed_origins, seconds, token=None, local_http=False
):
    url = registered_service_url(endpoint, allowed_origins, local_http=local_http)
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    if len(body) > MAX_REQUEST_BYTES:
        raise ValueError("Service request is too large")
    headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
    if token:
        if url.scheme != "https":
            raise ValueError("Use HTTPS for a service credential")
        headers["Authorization"] = f"Bearer {token}"
    request = httpx.Request("POST", url, content=body, headers=headers)
    generation = current_generation.get()
    if generation is not None:
        remaining = generation.before_outbound()
        if remaining is not None:
            seconds = min(seconds, remaining)
    with _portal as portal:
        return portal.call(_post, request, seconds, generation)


def verification_result_url(endpoint, value):
    if type(value) is int:
        value = str(value)
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9_~-][a-zA-Z0-9._~-]{0,254}", value
    ):
        raise ValueError("Invalid verification job reference")
    return f"{str(endpoint).rstrip('/')}/{value}"
