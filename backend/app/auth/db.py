from fastapi import Depends
from fastapi_users_db_sqlmodel import SQLModelUserDatabaseAsync
from fastapi_users_db_sqlmodel.access_token import SQLModelAccessTokenDatabaseAsync
from sqlalchemy.orm.attributes import set_committed_value
from sqlmodel import delete, update
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models import ApiKey, User, UserSession
from app.core.db import get_db_async_session


class UserDatabase(SQLModelUserDatabaseAsync):
    async def get(self, id):
        # An earlier lookup in this request may have cached an older credential version.
        return await self.session.get(self.user_model, id, populate_existing=True)

    async def upgrade_verified_password_hash(
        self, user: User, replacement: str
    ) -> bool:
        """Replace only the hash this request verified, even during a password change."""
        try:
            result = await self.session.exec(
                update(User)
                .where(
                    User.id == user.id,
                    User.hashed_password == user.hashed_password,
                    User.auth_version == user.auth_version,
                )
                .values(hashed_password=replacement)
                .execution_options(synchronize_session=False)
            )
            await self.session.commit()
            if result.rowcount == 1:
                # Keep the credential version that this login verified.
                set_committed_value(user, "hashed_password", replacement)
                return True
            return False
        except Exception:
            await self.session.rollback()
            raise

    async def update(self, user: User, update_dict: dict) -> User:
        credential_fields = {
            "hashed_password",
            "email",
            "is_active",
            "is_verified",
            "is_superuser",
        }
        if not credential_fields.intersection(update_dict):
            return await super().update(user, update_dict)
        try:
            await self.session.exec(
                update(User)
                .where(User.id == user.id)
                .values(**update_dict, auth_version=User.auth_version + 1)
                .execution_options(synchronize_session=False)
            )
            await self.session.exec(
                delete(UserSession).where(UserSession.user_id == user.id)
            )
            await self.session.exec(
                update(ApiKey).where(ApiKey.user_id == user.id).values(is_active=False)
            )
            await self.session.commit()
            await self.session.refresh(user)
            return user
        except Exception:
            await self.session.rollback()
            raise


async def get_user_db(session: AsyncSession = Depends(get_db_async_session)):
    yield UserDatabase(session, User)


async def get_user_session_db(
    session: AsyncSession = Depends(get_db_async_session),
):
    yield SQLModelAccessTokenDatabaseAsync(session, UserSession)
