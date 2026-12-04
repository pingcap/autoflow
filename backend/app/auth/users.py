import logging
import uuid
import contextlib
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from http import HTTPStatus
from typing import Optional

from fastapi import Depends, Request, Response, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from fastapi_users import BaseUserManager, FastAPIUsers, UUIDIDMixin
from fastapi_users.authentication import (
    AuthenticationBackend,
    CookieTransport,
)
from fastapi_users.authentication.strategy import DatabaseStrategy
from fastapi_users_db_sqlmodel import SQLModelUserDatabaseAsync
from fastapi_users_db_sqlmodel.access_token import SQLModelAccessTokenDatabaseAsync
from fastapi_users.exceptions import (
    InvalidPasswordException,
    UserAlreadyExists,
    UserNotExists,
)
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.config import AdminRole, settings
from app.core.db import get_db_async_session
from app.models import User, UserSession
from app.auth.db import get_user_db, get_user_session_db
from app.auth.api_keys import api_key_manager
from app.auth.hash_workers import run_bounded_hash
from app.auth.session_strategy import VersionedDatabaseStrategy
from app.auth.passwords import PASSWORD_REQUIREMENT, valid_new_password
from app.auth.schemas import UserCreate, UserUpdate

logger = logging.getLogger(__name__)


# Argon2 is memory-intensive. Allow one active verification and one waiter per API worker.
_password_workers = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="password-login"
)
_password_slots = BoundedSemaphore(2)


class UserManager(UUIDIDMixin, BaseUserManager[User, uuid.UUID]):
    reset_password_token_secret = settings.SECRET_KEY
    verification_token_secret = settings.SECRET_KEY

    async def authenticate(self, credentials: OAuth2PasswordRequestForm) -> User | None:
        try:
            user = await self.get_by_email(credentials.username)
        except UserNotExists:
            await run_bounded_hash(
                _password_workers,
                _password_slots,
                "Password verification busy",
                self.password_helper.hash,
                credentials.password,
            )
            return None

        verified, replacement = await run_bounded_hash(
            _password_workers,
            _password_slots,
            "Password verification busy",
            self.password_helper.verify_and_update,
            credentials.password,
            user.hashed_password,
        )
        if not verified:
            return None
        if (
            replacement is not None
            and not await self.user_db.upgrade_verified_password_hash(user, replacement)
        ):
            return None
        return user

    async def validate_password(self, password: str, user: UserCreate | User) -> None:
        if not valid_new_password(password):
            raise InvalidPasswordException(reason=PASSWORD_REQUIREMENT)

    async def on_after_register(self, user: User, request: Optional[Request] = None):
        print(f"User {user.id} has registered.")

    async def on_after_forgot_password(
        self, user: User, token: str, request: Optional[Request] = None
    ):
        logger.info("Password reset requested for user %s", user.id)

    async def on_after_request_verify(
        self, user: User, token: str, request: Optional[Request] = None
    ):
        logger.info("Verification requested for user %s", user.id)


async def get_user_manager(user_db: SQLModelUserDatabaseAsync = Depends(get_user_db)):
    yield UserManager(user_db)


cookie_transport = CookieTransport(
    cookie_name=settings.SESSION_COOKIE_NAME,
    cookie_max_age=settings.SESSION_COOKIE_MAX_AGE,
    cookie_secure=settings.SESSION_COOKIE_SECURE,
)


def get_database_strategy(
    user_session_db: SQLModelAccessTokenDatabaseAsync[UserSession] = Depends(
        get_user_session_db
    ),
) -> DatabaseStrategy:
    return VersionedDatabaseStrategy(
        user_session_db, lifetime_seconds=settings.SESSION_COOKIE_MAX_AGE
    )


auth_backend = AuthenticationBackend(
    name="database",
    transport=cookie_transport,
    get_strategy=get_database_strategy,
)

fastapi_users = FastAPIUsers[User, uuid.UUID](get_user_manager, [auth_backend])
verified_session_user = fastapi_users.current_user(
    optional=True, active=True, verified=True
)


async def current_user(
    request: Request,
    user: User | None = Depends(verified_session_user),
    session: AsyncSession = Depends(get_db_async_session),
) -> User:
    if user:
        # already authenticated with a valid session cookie
        return user

    # check for an API key
    user = await api_key_manager.get_active_user_from_request(session, request)
    if not user:
        raise HTTPException(status_code=HTTPStatus.UNAUTHORIZED)
    return user


def admin_roles(user: User) -> frozenset[AdminRole]:
    if not user.is_active or not user.is_verified:
        return frozenset()
    return settings.ADMIN_ROLE_GRANTS.get(user.id, frozenset())


def require_admin_role(role: AdminRole):
    async def authorize(
        response: Response, user: User | None = Depends(verified_session_user)
    ) -> User:
        if user is None:
            raise HTTPException(status_code=HTTPStatus.UNAUTHORIZED)
        if not user.is_superuser and role not in admin_roles(user):
            raise HTTPException(status_code=HTTPStatus.FORBIDDEN)
        response.headers["Cache-Control"] = "private, no-store"
        return user

    return authorize


usage_analyst = require_admin_role(AdminRole.USAGE_ANALYST)
knowledge_base_operator = require_admin_role(AdminRole.KNOWLEDGE_BASE_OPERATOR)


async def current_superuser(
    request: Request,
    user: User = Depends(verified_session_user),
    session: AsyncSession = Depends(get_db_async_session),
) -> User:
    if user:
        if user.is_superuser:
            return user
        raise HTTPException(status_code=HTTPStatus.FORBIDDEN)

    # check for an API key
    user = await api_key_manager.get_active_user_from_request(session, request)
    if not user:
        raise HTTPException(status_code=HTTPStatus.UNAUTHORIZED)
    if not user.is_superuser:
        raise HTTPException(status_code=HTTPStatus.FORBIDDEN)
    return user


async def optional_current_user(
    request: Request,
    user: User = Depends(
        fastapi_users.current_user(optional=True, active=True, verified=True)
    ),
    session: AsyncSession = Depends(get_db_async_session),
) -> Optional[User]:
    if user:
        # already authenticated with a valid session cookie
        return user

    # check for an API key
    return await api_key_manager.get_active_user_from_request(session, request)


get_user_db_context = contextlib.asynccontextmanager(get_user_db)
get_user_manager_context = contextlib.asynccontextmanager(get_user_manager)


async def create_user(
    session: AsyncSession,
    email: str,
    password: str,
    is_active: bool = True,
    is_verified: bool = True,
    is_superuser: bool = False,
) -> User:
    try:
        async with get_user_db_context(session) as user_db:
            async with get_user_manager_context(user_db) as user_manager:
                user = await user_manager.create(
                    UserCreate(
                        email=email,
                        password=password,
                        is_active=is_active,
                        is_verified=is_verified,
                        is_superuser=is_superuser,
                    )
                )
                return user
    except UserAlreadyExists:
        logger.warning("User registration rejected: duplicate account")
        raise


async def update_user_password(
    session: AsyncSession,
    user_id: uuid.UUID,
    new_password: str,
) -> User:
    try:
        async with get_user_db_context(session) as user_db:
            async with get_user_manager_context(user_db) as user_manager:
                user = await user_manager.get(user_id)
                if not user:
                    raise UserNotExists(f"User {user_id} does not exist")

                user_update = UserUpdate(password=new_password)
                await user_manager.update(user_update, user)
                # verify
                updated_user = await user_manager.get(user_id)
                return updated_user

    except UserNotExists as e:
        logger.error(str(e))
        raise
    except Exception:
        logger.error("Failed to update password for user %s", user_id)
        raise
