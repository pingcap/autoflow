from typing import Dict
from pydantic import BaseModel
from http import HTTPStatus
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlmodel import select

from app.auth.session_strategy import session_time_ago, session_token_digest
from app.api.deps import AsyncSessionDep, CurrentSuperuserDep, SessionDep
from app.core.config import settings
from app.models import UserSession
from app.security.langfuse_settings import read_public_configuration
from app.site_settings import SiteSetting, SettingValue, SettingType

router = APIRouter()


@router.get("/admin/site-settings", response_model=Dict[str, SettingValue])
def site_settings(user: CurrentSuperuserDep, session: SessionDep, response: Response):
    response.headers["Cache-Control"] = "no-store"
    catalog = SiteSetting.get_all_settings(force_check_db_cache=True)
    tracing = read_public_configuration(session)
    catalog["langfuse_host"].value = tracing["host"]
    catalog["langfuse_public_key"].value = tracing["public_key"]
    catalog["langfuse_secret_key"].configured = tracing["configured"]
    return catalog


class SettingUpdate(BaseModel):
    value: SettingType


async def require_recent_site_login(
    setting_name: str,
    request: Request,
    user: CurrentSuperuserDep,
    session: AsyncSessionDep,
) -> None:
    # These settings change shared widget content, external destinations or analytics.
    protected = setting_name.startswith(("custom_js_", "social_", "logo_in_")) or (
        setting_name in {"ga_id", "homepage_footer_links"}
    )
    if not protected:
        return
    token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if token and len(token) <= 43:
        recent = await session.exec(
            select(UserSession.user_id).where(
                UserSession.token == session_token_digest(token),
                UserSession.user_id == user.id,
                UserSession.auth_version == user.auth_version,
                UserSession.created_at >= session_time_ago(session, 600),
                UserSession.created_at <= session_time_ago(session, 0),
            )
        )
        if recent.first() is not None:
            return
    raise HTTPException(
        status_code=HTTPStatus.FORBIDDEN,
        detail="Sign in again, then return to this tab and save your change.",
        headers={"X-Autoflow-Reauthentication": "required"},
    )


@router.put(
    "/admin/site-settings/{setting_name}",
    status_code=HTTPStatus.NO_CONTENT,
    dependencies=[Depends(require_recent_site_login)],
    responses={
        HTTPStatus.BAD_REQUEST: {
            "content": {
                "application/json": {
                    "examples": {
                        "invalid_data_type": {
                            "summary": "Invalid data type",
                            "value": {"detail": "title must be of type `str`"},
                        },
                    }
                }
            },
        },
        HTTPStatus.NOT_FOUND: {
            "content": {
                "application/json": {
                    "examples": {
                        "setting_not_found": {
                            "summary": "Setting not found",
                            "value": {"detail": "Setting not found"},
                        },
                    }
                }
            },
        },
    },
)
def update_site_setting(
    session: SessionDep,
    user: CurrentSuperuserDep,
    setting_name: str,
    request: SettingUpdate,
):
    if not SiteSetting.setting_exists(setting_name):
        raise HTTPException(
            status_code=HTTPStatus.NOT_FOUND, detail="Setting not found"
        )

    try:
        SiteSetting.update_setting(
            session, setting_name, request.value, actor_id=user.id
        )
    except ValueError as e:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=str(e))
