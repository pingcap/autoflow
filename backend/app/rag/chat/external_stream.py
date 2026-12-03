"""Read bounded answer text and task references from an external chat engine."""

import asyncio
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
import json
import time
from urllib.parse import urlencode, urlsplit, urlunsplit
from uuid import UUID

import httpx
from anyio.from_thread import BlockingPortalProvider

from app.security.external_engine import validate_external_endpoint
from app.security.generation import current_generation


MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_LINE_BYTES = 64 * 1024
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_FRAMES = 16384
MAX_SECONDS = 120

# StreamingResponse can consume and finalize a synchronous iterator on different threads.
_portal_provider = BlockingPortalProvider()


@dataclass(frozen=True)
class ExternalPart:
    text: str = ""
    task_id: str | None = None


def task_reference(value: object) -> str | None:
    if not isinstance(value, str) or len(value) != 36:
        return None
    try:
        canonical = str(UUID(value))
    except ValueError:
        return None
    return canonical if canonical == value.lower() else None


def task_link(endpoint: str, task_id: str | None) -> str:
    if not task_id:
        return ""
    url = urlsplit(endpoint)
    public_host = url.netloc.rsplit("@", 1)[-1]
    path = url.path.removesuffix("/api/stream_execute_vm")
    return urlunsplit(
        (url.scheme, public_host, path, urlencode({"task_id": task_id}), "")
    )


def parse_part(line: bytes) -> ExternalPart | None:
    code, separator, payload = line.partition(b":")
    if not separator or code not in {b"0", b"3", b"8"}:
        return None
    if code == b"3":
        raise ValueError("External engine reported an error")
    data = json.loads(payload.decode("utf-8"))
    if code == b"0":
        if not isinstance(data, str):
            raise ValueError("Invalid external answer text")
        return ExternalPart(text=data)
    if isinstance(data, list) and data and isinstance(data[0], dict):
        reference = task_reference(data[0].get("task_id"))
        if reference:
            return ExternalPart(task_id=reference)
    return None


async def _read(url: str, body: bytes, generation) -> AsyncIterator[ExternalPart]:
    timeout = httpx.Timeout(15, connect=10)
    # The transport skips client-level URL logging and any ambient proxy or credentials.
    request = httpx.Request(
        "POST",
        url,
        content=body,
        headers={"Content-Type": "application/json", "Accept-Encoding": "identity"},
        extensions={"timeout": timeout.as_dict()},
    )
    async with httpx.AsyncHTTPTransport(trust_env=False) as transport:
        response = await transport.handle_async_request(request)
        try:
            response.request = request
            response.raise_for_status()
            if (
                response.headers.get("content-encoding", "identity").strip().lower()
                != "identity"
            ):
                raise ValueError("Unsupported external stream encoding")
            if int(response.headers.get("content-length", 0)) > MAX_RESPONSE_BYTES:
                raise ValueError("External response is too large")
            total = frames = 0
            pending = bytearray()
            async for chunk in response.aiter_raw():
                if generation is not None:
                    generation.check()
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    raise ValueError("External response is too large")
                pieces = chunk.split(b"\n")
                for index, piece in enumerate(pieces):
                    if len(pending) + len(piece) > MAX_LINE_BYTES:
                        raise ValueError("External event is too large")
                    pending.extend(piece)
                    if index < len(pieces) - 1:
                        frames += 1
                        if frames > MAX_FRAMES:
                            raise ValueError("Too many external events")
                        part = parse_part(bytes(pending))
                        pending.clear()
                        if part is not None:
                            yield part
            if pending:
                if frames >= MAX_FRAMES:
                    raise ValueError("Too many external events")
                part = parse_part(bytes(pending))
                if part is not None:
                    yield part
        finally:
            await response.aclose()


def external_answer_parts(url: str, params: dict) -> Iterator[ExternalPart]:
    validate_external_endpoint(url)
    body = json.dumps(params, ensure_ascii=False, allow_nan=False).encode()
    if len(body) > MAX_REQUEST_BYTES:
        raise ValueError("External request is too large")

    generation = current_generation.get()
    lease_seconds = generation.before_outbound() if generation is not None else None
    seconds = (
        min(MAX_SECONDS, lease_seconds) if lease_seconds is not None else MAX_SECONDS
    )
    deadline = time.monotonic() + seconds
    stream = _read(url, body, generation)

    async def next_part():
        if generation is not None:
            generation.check()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("External chat deadline exceeded")
        async with asyncio.timeout(remaining):
            return await anext(stream)

    with _portal_provider as portal:
        try:
            while True:
                try:
                    part = portal.call(next_part)
                except StopAsyncIteration:
                    return
                yield part
        finally:
            portal.call(stream.aclose)
