import hashlib

from datetime import datetime, timedelta, UTC

from sqlalchemy import func

from fastapi_users import exceptions
from fastapi_users.authentication.strategy import DatabaseStrategy
from app.security.audit import bind_actor, security_event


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
            if token:
                security_event("session_rejected")
            return None
        max_age = None
        if self.lifetime_seconds is not None:
            # TiDB stores the database session's CURRENT_TIMESTAMP in a DATETIME.
            # Project the cutoff into that same timezone, including for older rows.
            dialect = self.database.session.get_bind().dialect.name
            if dialect in {"mysql", "mariadb", "tidb"}:
                max_age = func.from_unixtime(
                    func.unix_timestamp() - self.lifetime_seconds
                )
            else:
                max_age = datetime.now(UTC) - timedelta(seconds=self.lifetime_seconds)
        access_token = await self.database.get_by_token(
            session_token_digest(token), max_age
        )
        if access_token is None:
            security_event("session_rejected")
            return None
        try:
            user = await user_manager.get(user_manager.parse_id(access_token.user_id))
        except (exceptions.UserNotExists, exceptions.InvalidID):
            security_event("session_rejected")
            return None
        if user.auth_version != access_token.auth_version:
            security_event("session_rejected")
            return None
        bind_actor(user)
        return user
