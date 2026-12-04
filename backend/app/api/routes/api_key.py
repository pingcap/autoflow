from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlmodel import select

from app.auth.key_policy import ApiKeyGrant
from app.security.audit import audit_context
from fastapi_pagination import Params, Page

from app.api.deps import AdminSessionDep, AsyncSessionDep
from app.auth.api_keys import api_key_manager
from app.models import ChatEngine, KnowledgeBase, PublicApiKey

router = APIRouter()


def key_request_id(response: Response) -> UUID:
    context = audit_context.get()
    request_id = UUID(context.request_id) if context else uuid4()
    response.headers["X-Request-ID"] = str(request_id)
    return request_id


KeyRequestId = Annotated[UUID, Depends(key_request_id)]


class CreateApiKeyRequest(ApiKeyGrant):
    description: str = Field(min_length=1, max_length=100)


class CreateApiKeyResponse(BaseModel):
    api_key: str


@router.post("/api-keys/scoped")
@router.post("/api-keys")
async def create_api_key(
    session: AsyncSessionDep,
    user: AdminSessionDep,
    request: CreateApiKeyRequest,
    request_id: KeyRequestId,
    response: Response,
) -> CreateApiKeyResponse:
    result = await session.exec(
        select(KnowledgeBase.id).where(
            KnowledgeBase.id.in_(request.knowledge_base_ids),
            KnowledgeBase.deleted_at == None,
        )
    )
    if set(result.all()) != set(request.knowledge_base_ids):
        raise HTTPException(status_code=400, detail="Select existing knowledge bases")
    engines = await session.exec(
        select(ChatEngine.id).where(
            ChatEngine.id.in_(request.chat_engine_ids), ChatEngine.deleted_at == None
        )
    )
    if set(engines.all()) != set(request.chat_engine_ids):
        raise HTTPException(status_code=400, detail="Select existing chat engines")
    grant = ApiKeyGrant.model_validate(request.model_dump(exclude={"description"}))
    _, raw_api_key = await api_key_manager.acreate_api_key(
        session, user, request.description, grant, request_id=request_id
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
