from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from app.core.config import Settings


def add_credentialed_cors(app: FastAPI, settings: Settings) -> None:
    if settings.BACKEND_CORS_ORIGINS:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[
                str(origin).rstrip("/") for origin in settings.BACKEND_CORS_ORIGINS
            ],
            allow_credentials=True,
            allow_methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            expose_headers=["X-Recommendations-Cache"],
            allow_headers=[
                "Content-Type",
                "Authorization",
                "X-CSRF-Guard",
                "X-Request-ID",
                "X-Chat-Id",
                "X-Recaptcha-Token",
            ],
        )
