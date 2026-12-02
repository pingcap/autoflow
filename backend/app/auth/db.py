from fastapi import Depends
from fastapi_users_db_sqlmodel import SQLModelUserDatabaseAsync
from fastapi_users_db_sqlmodel.access_token import SQLModelAccessTokenDatabaseAsync
from sqlmodel import update
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models import User, UserSession
from app.core.db import get_db_async_session


class UserDatabase(SQLModelUserDatabaseAsync):
    async def upgrade_verified_password_hash(
        self, user: User, replacement: str
    ) -> bool:
        """Replace only the hash this request verified, even during a password change."""
        try:
            result = await self.session.exec(
                update(User)
                .where(User.id == user.id, User.hashed_password == user.hashed_password)
                .values(hashed_password=replacement)
                .execution_options(synchronize_session=False)
            )
            await self.session.commit()
            if result.rowcount == 1:
                await self.session.refresh(user)
                return True
            return False
        except Exception:
            await self.session.rollback()
            raise


async def get_user_db(session: AsyncSession = Depends(get_db_async_session)):
    yield UserDatabase(session, User)


async def get_user_session_db(
    session: AsyncSession = Depends(get_db_async_session),
):
    yield SQLModelAccessTokenDatabaseAsync(session, UserSession)
