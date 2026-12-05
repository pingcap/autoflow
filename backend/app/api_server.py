from app.logger import protect_server_logs

from dotenv import load_dotenv
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.routing import APIRoute
from app.security.cors import add_credentialed_cors
from app.security.csrf import CSRFMiddleware
from app.security.generation import GenerationBodyLimitMiddleware
from app.security.audit import AuditMiddleware
from app.api.main import api_router
from app.core.config import settings
from app.site_settings import SiteSetting
from app.auth.browser_session import identify_browser
from app.security.api_headers import ApiApplication
from app.security.telemetry import configure_sentry


load_dotenv()


def custom_generate_unique_id(route: APIRoute) -> str:
    return f"{route.tags[0]}-{route.name}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    protect_server_logs()
    SiteSetting.update_db_cache()
    yield


app = ApiApplication(
    title=settings.PROJECT_NAME,
    openapi_url=settings.openapi_url,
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
add_credentialed_cors(app, settings)

app.add_middleware(AuditMiddleware, prefix=settings.API_V1_STR)

configure_sentry(app.routes)
