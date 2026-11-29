import asyncio
import json
from typing import Annotated

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, SecretStr, ValidationError, WrapValidator

from app.api.deps import CurrentSuperuserDep
from app.core.config import settings
from app.security.crawl_http import checked_url, origin

router = APIRouter()

CLOUD_ORIGINS = {
    "https://cloud.langfuse.com",
    "https://us.cloud.langfuse.com",
    "https://jp.cloud.langfuse.com",
    "https://hipaa.cloud.langfuse.com",
}
MAX_RESULT_BYTES = 65536
CHECK_SECONDS = 10
CHECK_FAILED = (
    "Langfuse verification failed. Check the credentials and registered host."
)


class LangfuseSetting(BaseModel):
    host: str = Field(default="https://us.cloud.langfuse.com", max_length=2048)
    public_key: str = Field(min_length=1, max_length=512)
    secret_key: SecretStr = Field(min_length=1, max_length=4096)


class LangfuseTestResult(BaseModel):
    success: bool
    error: str = ""


async def has_projects(config: LangfuseSetting) -> bool:
    base = checked_url(config.host)
    registered = CLOUD_ORIGINS | {
        origin(checked_url(url)) for url in settings.LANGFUSE_ALLOWED_ORIGINS
    }
    if base.query or base.fragment or origin(base) not in registered:
        return False
    target = str(base).rstrip("/") + "/api/public/projects"
    auth = httpx.BasicAuth(config.public_key, config.secret_key.get_secret_value())
    async with httpx.AsyncClient(
        trust_env=False, follow_redirects=False, timeout=httpx.Timeout(5)
    ) as client:
        async with client.stream(
            "GET", target, auth=auth, headers={"Accept-Encoding": "identity"}
        ) as response:
            if (
                response.status_code != 200
                or response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                return False
            body = bytearray()
            async for chunk in response.aiter_raw():
                if len(body) + len(chunk) > MAX_RESULT_BYTES:
                    return False
                body.extend(chunk)
            result = json.loads(body)
            return (
                isinstance(result, dict)
                and isinstance(result.get("data"), list)
                and bool(result["data"])
            )


def validate_settings(value, handler):
    try:
        return handler(value)
    except ValidationError:
        # Keep the typed OpenAPI schema while hiding submitted keys on validation errors.
        raise HTTPException(422, "Invalid Langfuse configuration") from None


@router.post("/admin/langfuse/test")
async def test_langfuse(
    user: CurrentSuperuserDep,
    config: Annotated[LangfuseSetting, WrapValidator(validate_settings)],
) -> LangfuseTestResult:
    try:
        success = await asyncio.wait_for(has_projects(config), timeout=CHECK_SECONDS)
    except (ValueError, httpx.HTTPError, asyncio.TimeoutError, RecursionError):
        success = False
    return LangfuseTestResult(success=success, error="" if success else CHECK_FAILED)
