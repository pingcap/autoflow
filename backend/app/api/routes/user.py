from fastapi import APIRouter

from app.api.deps import CurrentUserDep
from app.auth.schemas import UserRead
from app.auth.users import admin_roles
from app.core.config import AdminRole

router = APIRouter()


class CurrentUserRead(UserRead):
    admin_roles: list[AdminRole]


@router.get("/users/me", response_model=CurrentUserRead)
def me(user: CurrentUserDep):
    profile = UserRead.model_validate(user, from_attributes=True)
    return CurrentUserRead(
        **profile.model_dump(), admin_roles=sorted(admin_roles(user))
    )
