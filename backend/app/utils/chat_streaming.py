from collections.abc import Callable
from contextvars import copy_context

import anyio
from starlette.responses import StreamingResponse


class ChatStreamingResponse(StreamingResponse):
    """Keep the chat generator's tracing context across Starlette worker threads."""

    def __init__(
        self, iterator, *, on_close: Callable[[], None] | None = None, **kwargs
    ):
        self.on_close = on_close
        self.iterator = iterator
        self.context = copy_context()
        super().__init__(self, **kwargs)

    def __iter__(self):
        return self

    def __next__(self):
        return self.context.run(next, self.iterator)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self.context.run, self._close)

    def _close(self):
        try:
            self.iterator.close()
        finally:
            if self.on_close is not None:
                self.on_close()
