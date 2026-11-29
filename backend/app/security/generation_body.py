import anyio
from starlette.responses import JSONResponse


class GenerationBodyLimitMiddleware:
    def __init__(self, app, prefix="/api/v1", max_bytes=262_144):
        self.app = app
        self.chats_path = prefix.rstrip("/") + "/chats"
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        root = scope.get("root_path", "").rstrip("/")
        if root and path.startswith(root + "/"):
            path = path[len(root) :]
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or path.rstrip("/") != self.chats_path
        ):
            return await self.app(scope, receive, send)

        body = bytearray()
        try:
            with anyio.fail_after(15):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    if len(body) + len(chunk) > self.max_bytes:
                        return await JSONResponse(
                            {"detail": "Chat request body too large"}, 413
                        )(scope, receive, send)
                    body.extend(chunk)
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            return await JSONResponse({"detail": "Chat request body timed out"}, 408)(
                scope, receive, send
            )

        delivered = False

        async def bounded_receive():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, bounded_receive, send)
