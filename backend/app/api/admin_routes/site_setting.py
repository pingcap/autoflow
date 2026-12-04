from typing import Annotated, Dict
from pydantic import BaseModel
from http import HTTPStatus
from fastapi import APIRouter, Depends, HTTPException, Response

from app.api.deps import CurrentSuperuserDep, SessionDep
from app.site_settings import SiteSetting, SettingValue, SettingType

from app.auth.users import verified_session_user
from app.models import User
from app.security.langfuse_settings import TRACING_SETTINGS, has_saved_secret

router = APIRouter()


def site_setting_editor(
    setting_name: str,
    user: CurrentSuperuserDep,
    browser_user: Annotated[User | None, Depends(verified_session_user)],
) -> User:
    if setting_name in TRACING_SETTINGS and (
        browser_user is None or browser_user.id != user.id
    ):
        raise HTTPException(
            HTTPStatus.FORBIDDEN,
            "A verified administrator session is required for tracing settings",
        )
    return user


@router.get("/admin/site-settings", response_model=Dict[str, SettingValue])
def site_settings(user: CurrentSuperuserDep, session: SessionDep, response: Response):
    response.headers["Cache-Control"] = "no-store"
    catalog = SiteSetting.get_all_settings(force_check_db_cache=True)
    catalog["langfuse_secret_key"].configured = has_saved_secret(session)
    return catalog


class SettingUpdate(BaseModel):
    value: SettingType


@router.put(
    "/admin/site-settings/{setting_name}",
    status_code=HTTPStatus.NO_CONTENT,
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
    user: Annotated[User, Depends(site_setting_editor)],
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
