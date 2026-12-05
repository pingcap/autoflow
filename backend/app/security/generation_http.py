"""Apply the active request's deadline to model transports and streamed reads."""

from contextlib import contextmanager
import time

import httpx
from app.security.generation import current_generation
from app.security.generation_limits import GenerationExpired

MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class RequestBudget:
    def __init__(self):
        self.generation = current_generation.get()
        remaining = self.generation.before_outbound() if self.generation else None
        self.deadline = time.monotonic() + (60 if remaining is None else remaining)

    def check(self):
        if self.generation:
            self.generation.check()
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise GenerationExpired("Generation deadline exceeded")
        return remaining

    @contextmanager
    def check_socket_timeout(self):
        try:
            yield
        except httpx.TimeoutException:
            # A budget-limited socket can time out before another chunk arrives.
            # Keep a shorter, provider-specific timeout when time still remains.
            self.check()
            raise


def prepare(request):
    # Model verification and background tasks need bounded responses too, even
    # when they do not have a chat admission lease.
    scope = RequestBudget()
    remaining = scope.check()
    request.headers["Accept-Encoding"] = "identity"
    try:
        if len(request.content) > 2 * 1024 * 1024:
            raise GenerationExpired("Generation request body budget exceeded")
    except httpx.RequestNotRead:
        raise GenerationExpired("Streaming model uploads are disabled") from None
    previous = request.extensions.get("timeout", {})
    request.extensions["timeout"] = {
        key: min(previous.get(key) or 60, remaining, 60)
        for key in ("connect", "read", "write", "pool")
    }
    return scope


class LimitedStream(httpx.SyncByteStream):
    def __init__(self, stream, scope):
        self.stream, self.scope = stream, scope

    def __iter__(self):
        total = 0
        try:
            with self.scope.check_socket_timeout():
                for chunk in self.stream:
                    self.scope.check()
                    total += len(chunk)
                    if total > MAX_RESPONSE_BYTES:
                        raise GenerationExpired("Generation response budget exceeded")
                    yield chunk
        except BaseException:
            self.close()
            raise

    def close(self):
        self.stream.close()


class LimitedAsyncStream(httpx.AsyncByteStream):
    def __init__(self, stream, scope):
        self.stream, self.scope = stream, scope

    async def __aiter__(self):
        total = 0
        try:
            with self.scope.check_socket_timeout():
                async for chunk in self.stream:
                    self.scope.check()
                    total += len(chunk)
                    if total > MAX_RESPONSE_BYTES:
                        raise GenerationExpired("Generation response budget exceeded")
                    yield chunk
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self):
        await self.stream.aclose()


class GenerationTransport(httpx.HTTPTransport):
    def handle_request(self, request):
        scope = prepare(request)
        with scope.check_socket_timeout():
            response = super().handle_request(request)
        if scope:
            if (
                response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                response.close()
                raise GenerationExpired("Compressed model responses are disabled")
            response.stream = LimitedStream(response.stream, scope)
        return response


class GenerationAsyncTransport(httpx.AsyncHTTPTransport):
    async def handle_async_request(self, request):
        scope = prepare(request)
        with scope.check_socket_timeout():
            response = await super().handle_async_request(request)
        if scope:
            if (
                response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                await response.aclose()
                raise GenerationExpired("Compressed model responses are disabled")
            response.stream = LimitedAsyncStream(response.stream, scope)
        return response
