import base64
import hashlib
import re
import secrets
import string
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from typing import Optional, Tuple
from uuid import UUID

from fastapi import Request
from sqlmodel import Session, select, update
from sqlmodel.ext.asyncio.session import AsyncSession
from fastapi_pagination import Params, Page
from fastapi_pagination.ext.sqlmodel import paginate

from app.auth.hash_workers import run_bounded_hash
from app.auth.key_history import key_event
from app.models import ApiKey, User


def generate_api_key(length=50):
    characters = string.ascii_letters + string.digits
    api_key = "".join(secrets.choice(characters) for _ in range(length))
    return "ta-" + api_key


API_KEY_HEADER = "Authorization"
BEARER_PREFIX = "Bearer "
ISSUED_KEY = re.compile(r"ta-[A-Za-z0-9]{50}", re.ASCII)

# Each process admits two derivations and at most two queued requests.
_hash_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="api-key")
_hash_slots = BoundedSemaphore(4)


def display_api_key(api_key: str) -> str:
    return api_key[:7] + "...." + api_key[-3:]


def get_api_key_from_request(request: Request) -> str | None:
    api_key_header = request.headers.get(API_KEY_HEADER)
    if api_key_header is None:
        return None

    if not api_key_header.startswith(BEARER_PREFIX):
        return None

    return api_key_header[len(BEARER_PREFIX) :].strip()


def encrypt_api_key(api_key: str) -> str:
    # An empty salt is used because we need to look tokens up solely by
    # their hashed value. Additionally, tokens are always cryptographically
    # pseudo-random and unique, therefore salting provides no
    # additional security.
    algorithm = "pbkdf2_sha512"
    api_key = api_key.encode("utf-8")
    salt = b""
    iterations = 20_000
    hash = hashlib.pbkdf2_hmac("sha512", api_key, salt, iterations)
    hash = base64.b64encode(hash).decode("ascii").strip()
    return "%s$%d$%s" % (algorithm, iterations, hash)


async def derive_api_key(api_key: str) -> str:
    return await run_bounded_hash(
        _hash_workers,
        _hash_slots,
        "API key verification busy",
        encrypt_api_key,
        api_key,
    )


class ApiKeyManager:
    def _persist_key(
        self,
        session: Session,
        user: User,
        description: str,
        raw: str,
        digest: str,
        request_id: UUID | None = None,
    ) -> Tuple[ApiKey, str]:
        key = ApiKey(
            hashed_secret=digest,
            api_key_display=display_api_key(raw),
            user_id=user.id,
            auth_version=user.auth_version,
            description=description,
        )
        try:
            session.add(key)
            session.flush()
            session.add(
                key_event(
                    "issue_api_key",
                    key.id,
                    user.id,
                    source="admin_session" if request_id else "application",
                    request_id=request_id,
                    issued_version=key.auth_version,
                )
            )
            session.commit()
        except Exception:
            session.rollback()
            raise
        session.refresh(key)
        return key, raw

    async def acreate_api_key(
        self,
        session: AsyncSession,
        user: User,
        description: str,
        *,
        request_id: UUID | None = None,
    ) -> Tuple[ApiKey, str]:
        raw = generate_api_key()
        digest = await derive_api_key(raw)
        return await session.run_sync(
            self._persist_key, user, description, raw, digest, request_id
        )

    def create_api_key(
        self, session: Session, user: User, description: str
    ) -> Tuple[ApiKey, str]:
        raw = generate_api_key()
        return self._persist_key(session, user, description, raw, encrypt_api_key(raw))

    async def get_active_user_by_raw_api_key(
        self, session: AsyncSession, api_key: str | None
    ) -> Optional[User]:
        if not api_key or len(api_key) != 53 or not ISSUED_KEY.fullmatch(api_key):
            return None
        # The display hint only selects candidates. Authentication below still
        # requires the full stored digest and checks that the key is active.
        candidates = await session.exec(
            select(ApiKey.id)
            .where(
                ApiKey.api_key_display == display_api_key(api_key),
                ApiKey.is_active == True,
            )
            .limit(1)
        )
        if candidates.first() is None:
            return None
        hashed_api_key = await derive_api_key(api_key)
        results = await session.exec(
            select(User)
            .join(ApiKey, ApiKey.user_id == User.id)
            .where(
                ApiKey.is_active.is_(True),
                ApiKey.hashed_secret == hashed_api_key,
                ApiKey.auth_version == User.auth_version,
                User.is_active.is_(True),
                User.is_verified.is_(True),
            )
            .execution_options(populate_existing=True)
        )
        return results.first()

    async def get_active_user_from_request(
        self, session: AsyncSession, request: Request
    ) -> Optional[User]:
        api_key = get_api_key_from_request(request)
        return await self.get_active_user_by_raw_api_key(session, api_key)

    async def list_api_keys(
        self, session: AsyncSession, user: User, params: Params
    ) -> Page[ApiKey]:
        api_keys = await paginate(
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
