from fastapi import FastAPI
from starlette._utils import get_route_path
from starlette.datastructures import MutableHeaders
from starlette.types import Message, Receive, Scope, Send

from app.core.config import Environment, settings


class ApiApplication(FastAPI):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or settings.ENVIRONMENT == Environment.LOCAL:
            await super().__call__(scope, receive, send)
            return

        policy = "frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
        docs_page = self.openapi_url and get_route_path(scope) in (
            self.docs_url,
            self.redoc_url,
            self.swagger_ui_oauth2_redirect_url,
        )
        if not docs_page:
            policy = "default-src 'none'; form-action 'none'; " + policy

        # Apply to streaming responses and to errors rendered by FastAPI itself.
        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("Content-Security-Policy", policy)
                headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault("Strict-Transport-Security", "max-age=31536000")
                headers.setdefault("X-Content-Type-Options", "nosniff")
            await send(message)

        await super().__call__(scope, receive, send_with_headers)
