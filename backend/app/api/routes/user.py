from typing import Annotated

from fastapi import APIRouter, Depends, Response

from app.api.deps import CurrentUserDep
from app.auth.schemas import UserRead
from app.auth.users import admin_roles, verified_browser_user
from app.core.config import AdminRole
from app.models import User

router = APIRouter()


class CurrentUserRead(UserRead):
    admin_roles: list[AdminRole]


@router.get("/users/me", response_model=CurrentUserRead)
def me(
    user: CurrentUserDep,
    session_user: Annotated[User | None, Depends(verified_browser_user)],
    response: Response,
):
    response.headers["Cache-Control"] = "private, no-store"
    profile = UserRead.model_validate(user, from_attributes=True)
    return CurrentUserRead(
        **profile.model_dump(),
        admin_roles=sorted(admin_roles(user))
        if session_user and session_user.id == user.id
        else [],
    )
