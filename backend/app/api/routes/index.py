from fastapi import APIRouter, Depends, Response
from sqlmodel import text

from app.api.deps import SessionDep
from app.api.routes.models import SystemConfigStatusResponse
from app.auth.chat_engines import can_use_private_engines
from app.auth.users import fastapi_users
from app.models import User
from app.site_settings import SiteSetting
from app.rag.chat.chat_service import (
    check_rag_required_config,
    check_rag_optional_config,
    check_rag_config_need_migration,
)

router = APIRouter()
bootstrap_session_user = fastapi_users.current_user(
    optional=True, active=True, verified=True
)


@router.get("/healthz")
def status(session: SessionDep):
    now = session.exec(text("SELECT NOW()")).scalar()
    return {"now": now}


@router.get("/site-config")
def site_config() -> dict:
    return SiteSetting.get_client_settings()


@router.get("/system/bootstrap-status")
def system_bootstrap_status(
    session: SessionDep,
    response: Response,
    user: User | None = Depends(bootstrap_session_user),
) -> SystemConfigStatusResponse:
    response.headers["Cache-Control"] = "private, no-store"
    required_config_check_status = check_rag_required_config(session)
    optional_config_check_status = check_rag_optional_config(session)
    need_migration_status = check_rag_config_need_migration(
        session, include_private=can_use_private_engines(user)
    )

    return SystemConfigStatusResponse(
        required=required_config_check_status,
        optional=optional_config_check_status,
        need_migration=need_migration_status,
    )
