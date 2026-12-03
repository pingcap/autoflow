from typing import Annotated

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel
from fastapi_pagination import Params, Page

from app.api.deps import AsyncSessionDep
from app.auth.api_keys import api_key_manager
from app.auth.users import fastapi_users
from app.models import PublicApiKey, User

router = APIRouter()
AdminSessionDep = Annotated[
    User,
    Depends(fastapi_users.current_user(active=True, verified=True, superuser=True)),
]


class CreateApiKeyRequest(BaseModel):
    description: str


class CreateApiKeyResponse(BaseModel):
    api_key: str


@router.post("/api-keys")
async def create_api_key(
    session: AsyncSessionDep,
    user: AdminSessionDep,
    request: CreateApiKeyRequest,
    response: Response,
) -> CreateApiKeyResponse:
    _, raw_api_key = await api_key_manager.acreate_api_key(
        session, user, request.description
    )
    response.headers["Cache-Control"] = "private, no-store"
    return CreateApiKeyResponse(api_key=raw_api_key)


@router.get("/api-keys")
async def list_api_keys(
    session: AsyncSessionDep,
    user: AdminSessionDep,
    response: Response,
    params: Params = Depends(),
) -> Page[PublicApiKey]:
    response.headers["Cache-Control"] = "private, no-store"
    return await api_key_manager.list_api_keys(session, user, params)


@router.delete("/api-keys/{api_key_id}")
async def delete_api_key(
    session: AsyncSessionDep, user: AdminSessionDep, api_key_id: int
):
    return await api_key_manager.delete_api_key(session, user, api_key_id)
