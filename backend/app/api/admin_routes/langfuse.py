import asyncio
import json
from typing import Annotated

import httpx
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field, SecretStr, ValidationError, WrapValidator

from app.api.deps import AdminSessionDep, CurrentSuperuserDep, SessionDep
from sqlmodel import select
from app.models import SiteSetting
from app.security.crawl_http import checked_url, origin
from app.staff_action import create_staff_action_log
from app.security.langfuse_settings import (
    CONFIG_NAME,
    ConfigurationConflict,
    LangfuseConfigurationError,
    LangfuseUpdate,
    read_public_configuration,
    save_configuration,
    validate_host,
)

router = APIRouter()

MAX_RESULT_BYTES = 65536
CHECK_SECONDS = 10
CHECK_FAILED = (
    "Langfuse verification failed. Check the credentials and registered host."
)


class LangfuseSetting(BaseModel):
    host: str = Field(default="https://us.cloud.langfuse.com", max_length=2048)
    public_key: str = Field(min_length=1, max_length=512)
    secret_key: SecretStr = Field(min_length=1, max_length=4096)


class LangfuseConfigurationView(BaseModel):
    host: str
    public_key: str
    configured: bool
    registered: bool
    revision: str
    migration_required: bool


class LangfuseTestResult(BaseModel):
    success: bool
    error: str = ""


async def has_projects(config: LangfuseSetting) -> bool:
    target = validate_host(config.host) + "/api/public/projects"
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


@router.get("/admin/langfuse", response_model=LangfuseConfigurationView)
def get_langfuse(user: CurrentSuperuserDep, session: SessionDep, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return read_public_configuration(session)


@router.put("/admin/langfuse", response_model=LangfuseConfigurationView)
def update_langfuse(
    user: AdminSessionDep,
    session: SessionDep,
    request: Annotated[LangfuseUpdate, WrapValidator(validate_settings)],
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        previous = read_public_configuration(session)
        result = save_configuration(session, request)
        fields = ["host", "public_key"]
        if request.secret_key is not None or request.clear_secret:
            fields.append("credentials")
        setting_id = session.exec(
            select(SiteSetting.id).where(SiteSetting.name == CONFIG_NAME)
        ).one()
        create_staff_action_log(
            session,
            "update_tracing_setting",
            "site_settings",
            setting_id,
            {
                "origin": (
                    origin(checked_url(previous["host"]))
                    if previous["registered"]
                    else None
                )
            },
            {
                "origin": origin(checked_url(result["host"])),
                "configured": result["configured"],
                "actor_id": str(user.id),
                "fields": fields,
            },
            commit=False,
        )
        session.commit()
        return result
    except ConfigurationConflict as error:
        session.rollback()
        raise HTTPException(409, str(error)) from None
    except LangfuseConfigurationError as error:
        session.rollback()
        raise HTTPException(400, str(error)) from None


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
