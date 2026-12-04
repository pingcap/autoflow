import string
import secrets
import hashlib
import re
from datetime import datetime, timedelta, UTC
from pydantic import ValidationError
from fastapi import HTTPException
from app.auth.key_history import key_event
from app.auth.key_policy import ApiKeyGrant
from app.core.config import settings
from typing import Optional, Tuple

from fastapi import Request
from sqlmodel import Session, select, update
from sqlmodel.ext.asyncio.session import AsyncSession
from fastapi_pagination import Params, Page
from fastapi_pagination.ext.sqlmodel import apaginate

from app.models import ApiKey, User, KnowledgeBase, Chat, ChatEngine
from uuid import UUID
from app.security.audit import bind_actor, security_event


def generate_api_key(length=50):
    characters = string.ascii_letters + string.digits
    api_key = "".join(secrets.choice(characters) for _ in range(length))
    return "ta-" + api_key


API_KEY_HEADER = "Authorization"
BEARER_PREFIX = "Bearer "
ISSUED_KEY = re.compile(r"ta-[A-Za-z0-9]{50}", re.ASCII)


def display_api_key(api_key: str) -> str:
    return api_key[:7] + "...." + api_key[-3:]


def get_api_key_from_request(request: Request) -> str | None:
    api_key_header = request.headers.get(API_KEY_HEADER)
    if api_key_header is None:
        return None

    if not api_key_header.startswith(BEARER_PREFIX):
        return None

    return api_key_header[len(BEARER_PREFIX) :].strip()


def hash_api_key(api_key: str) -> str:
    # Keys contain 50 cryptographically random alphanumeric characters. A fast
    # domain-separated digest is sufficient for these high-entropy credentials.
    # The v2 format also prevents an old worker that ignores scopes from accepting
    # newly issued credentials during a deployment.
    return (
        "sha256-v2$"
        + hashlib.sha256(b"autoflow-api-key-v2\0" + api_key.encode()).hexdigest()
    )


class ApiKeyManager:
    async def acreate_api_key(
        self,
        session: AsyncSession,
        user: User,
        description: str,
        grant: ApiKeyGrant,
        *,
        request_id: UUID | None = None,
    ) -> Tuple[ApiKey, str]:
        return await session.run_sync(
            self.create_api_key, user, description, grant, request_id=request_id
        )

    def create_api_key(
        self,
        session: Session,
        user: User,
        description: str,
        grant: ApiKeyGrant,
        *,
        request_id: UUID | None = None,
    ) -> Tuple[ApiKey, str]:
        api_key = generate_api_key()
        hashed_api_key = hash_api_key(api_key)
        api_key_obj = ApiKey(
            hashed_secret=hashed_api_key,
            api_key_display=display_api_key(api_key),
            user_id=user.id,
            auth_version=user.auth_version,
            description=description,
            scopes=sorted(set(grant.scopes)),
            chat_engine_ids=sorted(set(grant.chat_engine_ids)),
            knowledge_base_ids=sorted(set(grant.knowledge_base_ids)),
            expires_at=datetime.now(UTC).replace(microsecond=0)
            + timedelta(days=grant.expires_in_days),
        )
        try:
            session.add(api_key_obj)
            session.flush()
            session.add(
                key_event(
                    "issue_api_key",
                    api_key_obj.id,
                    user.id,
                    source="admin_session" if request_id else "application",
                    request_id=request_id,
                    issued_key=api_key_obj,
                )
            )
            session.commit()
        except Exception:
            session.rollback()
            raise
        session.refresh(api_key_obj)
        return api_key_obj, api_key

    async def _authenticate(self, session: AsyncSession, api_key: str | None):
        if not api_key or not ISSUED_KEY.fullmatch(api_key):
            return None
        hashed_api_key = hash_api_key(api_key)
        results = await session.exec(
            select(ApiKey, User)
            .join(User, ApiKey.user_id == User.id)
            .where(
                ApiKey.is_active.is_(True),
                ApiKey.hashed_secret == hashed_api_key,
                ApiKey.expires_at > datetime.now(UTC),
                ApiKey.auth_version == User.auth_version,
                User.is_active.is_(True),
                User.is_verified.is_(True),
            )
            .execution_options(populate_existing=True)
        )
        match = results.first()
        if match is None:
            return None
        key, user = match
        if key.expires_at is None:
            return None
        expiry = (
            key.expires_at.replace(tzinfo=UTC)
            if key.expires_at.tzinfo is None
            else key.expires_at
        )
        if expiry <= datetime.now(UTC):
            return None
        try:
            ApiKeyGrant(
                scopes=key.scopes,
                knowledge_base_ids=key.knowledge_base_ids or [],
                chat_engine_ids=key.chat_engine_ids or [],
            )
        except ValidationError:
            return None
        return key, user

    async def get_active_user_by_raw_api_key(
        self, session: AsyncSession, api_key: str
    ) -> Optional[User]:
        authenticated = await self._authenticate(session, api_key)
        if not authenticated:
            security_event("api_key_rejected")
        return authenticated[1] if authenticated else None

    async def get_active_user_from_request(
        self, session: AsyncSession, request: Request
    ) -> Optional[User]:
        raw_key = get_api_key_from_request(request)
        if raw_key is None:
            if request.headers.get(API_KEY_HEADER) is not None:
                security_event("api_key_rejected")
                raise HTTPException(status_code=401, detail="Invalid API key")
            return None
        authenticated = await self._authenticate(session, raw_key)
        if not authenticated:
            security_event("api_key_rejected")
            raise HTTPException(status_code=401, detail="Invalid API key")
        key, user = authenticated
        request.state.api_key_id = key.id
        bind_actor(user, request)
        required_scope = {
            f"{settings.API_V1_STR}/chats": "chat:write",
            f"{settings.API_V1_STR}/retrieve/chunks": "retrieve:chunks",
            f"{settings.API_V1_STR}/retrieve/knowledge_graph": "retrieve:graph",
        }.get(request.url.path)
        if (
            request.method != "POST"
            or not required_scope
            or required_scope not in key.scopes
        ):
            raise HTTPException(
                status_code=403, detail="API key does not permit this operation"
            )
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError()
        except (ValueError, TypeError):
            raise HTTPException(
                status_code=403, detail="An explicit resource scope is required"
            ) from None
        if required_scope == "chat:write":
            await self._authorize_chat(session, request, payload, key, user)
        else:
            try:
                ids = payload["retrieval_config"]["knowledge_base_ids"]
                if (
                    not isinstance(ids, list)
                    or not 1 <= len(ids) <= 100
                    or any(type(item) is not int or item <= 0 for item in ids)
                ):
                    raise ValueError()
            except (ValueError, KeyError, TypeError):
                raise HTTPException(
                    status_code=403,
                    detail="An explicit knowledge-base scope is required",
                ) from None
            if not set(ids).issubset(key.knowledge_base_ids):
                raise HTTPException(
                    status_code=403,
                    detail="Knowledge base is outside this API key's scope",
                )
            available = await session.exec(
                select(KnowledgeBase.id).where(
                    KnowledgeBase.id.in_(ids), KnowledgeBase.deleted_at == None
                )
            )
            if set(available.all()) != set(ids):
                raise HTTPException(
                    status_code=403, detail="Knowledge base is unavailable"
                )
        request.state.auth_method = "api_key"
        request.state.api_key_id = key.id
        request.state.user_id = str(user.id)
        bind_actor(user, request)
        security_event("api_key_accepted")
        return user

    async def _authorize_chat(self, session, request, payload, key, user):
        query = select(ChatEngine.id, ChatEngine.name).where(
            ChatEngine.id.in_(key.chat_engine_ids), ChatEngine.deleted_at == None
        )
        if payload.get("chat_id"):
            try:
                chat_id = UUID(str(payload["chat_id"]))
            except ValueError:
                raise HTTPException(
                    status_code=403, detail="Chat is outside this API key's scope"
                ) from None
            result = await session.exec(
                select(Chat.engine_id).where(
                    Chat.id == chat_id,
                    Chat.user_id == user.id,
                    Chat.api_key_id == key.id,
                    Chat.deleted_at == None,
                )
            )
            engine_id = result.first()
            if engine_id is None:
                raise HTTPException(
                    status_code=403, detail="Chat is outside this API key's scope"
                )
            query = query.where(ChatEngine.id == engine_id)
        else:
            name = payload.get("chat_engine", "default")
            if not isinstance(name, str) or not 1 <= len(name) <= 100:
                raise HTTPException(status_code=403, detail="Invalid chat engine")
            query = (
                query.where(ChatEngine.is_default == True)
                if name == "default"
                else query.where(ChatEngine.name == name)
            )
        result = await session.exec(query)
        engine = result.first()
        if engine is None:
            raise HTTPException(
                status_code=403, detail="Chat engine is outside this API key's scope"
            )
        request.state.api_key_engine_name = engine[1]
        request.state.api_key_engine_ids = tuple(key.chat_engine_ids)

    async def list_api_keys(
        self, session: AsyncSession, user: User, params: Params
    ) -> Page[ApiKey]:
        api_keys = await apaginate(
            session,
            select(ApiKey)
            .where(
                ApiKey.user_id == user.id,
                ApiKey.is_active.is_(True),
                ApiKey.auth_version == user.auth_version,
            )
            .order_by(ApiKey.created_at.desc()),
            params,
        )
        return api_keys

    async def delete_api_key(
        self,
        session: AsyncSession,
        user: User,
        api_key_id: int,
        *,
        request_id: UUID | None = None,
    ):
        try:
            result = await session.exec(
                update(ApiKey)
                .where(
                    ApiKey.id == api_key_id,
                    ApiKey.user_id == user.id,
                    ApiKey.is_active.is_(True),
                )
                .values(is_active=False)
            )
            if result.rowcount != 1:
                return
            session.add(
                key_event(
                    "revoke_api_key",
                    api_key_id,
                    user.id,
                    source="admin_session" if request_id else "application",
                    request_id=request_id,
                )
            )
            await session.commit()
        except Exception:
            await session.rollback()
            raise


api_key_manager = ApiKeyManager()
