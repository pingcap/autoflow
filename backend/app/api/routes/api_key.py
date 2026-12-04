from uuid import UUID, uuid4
from typing import Annotated

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel
from fastapi_pagination import Params, Page

from app.api.deps import AdminSessionDep, AsyncSessionDep
from app.auth.api_keys import api_key_manager
from app.models import PublicApiKey

router = APIRouter()


def key_request_id(response: Response) -> UUID:
    request_id = uuid4()
    response.headers["X-Request-ID"] = str(request_id)
    return request_id


KeyRequestId = Annotated[UUID, Depends(key_request_id)]


class CreateApiKeyRequest(BaseModel):
    description: str


class CreateApiKeyResponse(BaseModel):
    api_key: str


@router.post("/api-keys")
async def create_api_key(
    session: AsyncSessionDep,
    user: AdminSessionDep,
    request: CreateApiKeyRequest,
    request_id: KeyRequestId,
    response: Response,
) -> CreateApiKeyResponse:
    _, raw_api_key = await api_key_manager.acreate_api_key(
        session, user, request.description, request_id=request_id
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
    session: AsyncSessionDep,
    user: AdminSessionDep,
    api_key_id: int,
    request_id: KeyRequestId,
):
    return await api_key_manager.delete_api_key(
        session, user, api_key_id, request_id=request_id
    )
