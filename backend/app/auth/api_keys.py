import asyncio
import base64
import hashlib
import re
import secrets
import string
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from typing import Optional, Tuple

from fastapi import HTTPException, Request
from sqlmodel import Session, select
from sqlmodel.ext.asyncio.session import AsyncSession
from fastapi_pagination import Params, Page
from fastapi_pagination.ext.sqlmodel import paginate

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
    if not _hash_slots.acquire(blocking=False):
        raise HTTPException(
            503, "API key verification busy", headers={"Retry-After": "1"}
        )
    try:
        future = _hash_workers.submit(encrypt_api_key, api_key)
    except RuntimeError:
        _hash_slots.release()
        raise
    # Hold the slot until the work ends even when the HTTP request is cancelled.
    future.add_done_callback(lambda _: _hash_slots.release())
    return await asyncio.wrap_future(future)


class ApiKeyManager:
    async def acreate_api_key(
        self, session: AsyncSession, user: User, description: str
    ) -> Tuple[ApiKey, str]:
        api_key = generate_api_key()
        hashed_api_key = await derive_api_key(api_key)
        api_key_obj = ApiKey(
            hashed_secret=hashed_api_key,
            api_key_display=display_api_key(api_key),
            user_id=user.id,
            description=description,
        )
        session.add(api_key_obj)
        await session.commit()
        await session.refresh(api_key_obj)
        return api_key_obj, api_key

    def create_api_key(
        self, session: Session, user: User, description: str
    ) -> Tuple[ApiKey, str]:
        api_key = generate_api_key()
        hashed_api_key = encrypt_api_key(api_key)
        api_key_obj = ApiKey(
            hashed_secret=hashed_api_key,
            api_key_display=display_api_key(api_key),
            user_id=user.id,
            description=description,
        )
        session.add(api_key_obj)
        session.commit()
        session.refresh(api_key_obj)
        return api_key_obj, api_key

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
            select(ApiKey).where(
                ApiKey.is_active == True,
                ApiKey.hashed_secret == hashed_api_key,
            )
        )
        api_key_obj = results.first()
        if not api_key_obj:
            return None

        user = await session.get(User, api_key_obj.user_id)
        if not user or not (user.is_active and user.is_verified):
            return None
        return user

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
            .where(ApiKey.user == user, ApiKey.is_active == True)
            .order_by(ApiKey.created_at.desc()),
            params,
        )
        return api_keys

    async def delete_api_key(self, session: AsyncSession, user: User, api_key_id: int):
        result = await session.exec(
            select(ApiKey).where(
                ApiKey.id == api_key_id,
                ApiKey.user_id == user.id,
                ApiKey.is_active == True,
            )
        )
        api_key = result.first()
        if api_key:
            api_key.is_active = False
            await session.commit()


api_key_manager = ApiKeyManager()
