import hashlib
from datetime import datetime, timedelta, UTC

from fastapi_users import exceptions
from fastapi_users.authentication.strategy import DatabaseStrategy


def session_token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class VersionedDatabaseStrategy(DatabaseStrategy):
    def _create_access_token_dict(self, user):
        return {
            **super()._create_access_token_dict(user),
            "auth_version": user.auth_version,
        }

    async def write_token(self, user):
        attributes = self._create_access_token_dict(user)
        bearer = attributes["token"]
        attributes["token"] = session_token_digest(bearer)
        await self.database.create(attributes)
        return bearer

    async def destroy_token(self, token, user):
        if token and len(token) <= 43:
            await super().destroy_token(session_token_digest(token), user)

    async def read_token(self, token, user_manager):
        if not token or len(token) > 43:
            return None
        max_age = (
            datetime.now(UTC) - timedelta(seconds=self.lifetime_seconds)
            if self.lifetime_seconds
            else None
        )
        credential = await self.database.get_by_token(
            session_token_digest(token), max_age
        )
        if credential is None:
            return None
        try:
            user = await user_manager.get(user_manager.parse_id(credential.user_id))
        except (exceptions.UserNotExists, exceptions.InvalidID):
            return None
        return user if credential.auth_version == user.auth_version else None
