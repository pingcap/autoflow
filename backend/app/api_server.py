from app.logger import protect_server_logs
import sentry_sdk

from dotenv import load_dotenv
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.routing import APIRoute, iter_route_contexts
from starlette.middleware.cors import CORSMiddleware
from app.security.csrf import CSRFMiddleware
from app.security.generation import GenerationBodyLimitMiddleware
from app.security.audit import AuditMiddleware
from app.api.main import api_router
from app.core.config import settings
from app.site_settings import SiteSetting
from app.auth.browser_session import identify_browser
from app.security.telemetry import privacy_options


load_dotenv()


def custom_generate_unique_id(route: APIRoute) -> str:
    return f"{route.tags[0]}-{route.name}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    protect_server_logs()
    SiteSetting.update_db_cache()
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    generate_unique_id_function=custom_generate_unique_id,
    lifespan=lifespan,
)


app.middleware("http")(identify_browser)

app.include_router(api_router, prefix=settings.API_V1_STR)


# Origin checks run before browser cookies are created. CORS remains outermost so
# valid preflights do not create identities and trusted clients can read errors.
app.add_middleware(GenerationBodyLimitMiddleware, prefix=settings.API_V1_STR)
app.add_middleware(
    CSRFMiddleware,
    allowed_origins=[settings.server_host, *settings.BACKEND_CORS_ORIGINS],
    cookie_names=[settings.SESSION_COOKIE_NAME, settings.BROWSER_ID_COOKIE_NAME],
)
if settings.BACKEND_CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            str(origin).rstrip("/") for origin in settings.BACKEND_CORS_ORIGINS
        ],
        allow_credentials=True,
        allow_methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "Authorization",
            "X-CSRF-Guard",
            "X-Request-ID",
            "X-Recaptcha-Token",
        ],
    )

app.add_middleware(AuditMiddleware, prefix=settings.API_V1_STR)

if settings.SENTRY_DSN and settings.ENVIRONMENT != "local":
    sentry_sdk.init(
        dsn=str(settings.SENTRY_DSN),
        environment=settings.ENVIRONMENT.value,
        enable_tracing=True,
        traces_sample_rate=settings.SENTRY_TRACES_SAMPLE_RATE,
        **privacy_options(iter_route_contexts(app.routes)),
    )
