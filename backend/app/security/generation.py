"""Reserve shared model capacity only after authorizing the requested work."""

from functools import lru_cache
from uuid import UUID

from fastapi import HTTPException, Request
from redis import Redis

from app.core.config import settings
from app.models import User
from app.security.generation_limits import (
    GenerationLease,
    GenerationLimiter,
    GenerationRateLimited,
    GenerationUnavailable,
)


@lru_cache(maxsize=1)
def get_generation_limiter() -> GenerationLimiter:
    url = settings.GENERATION_REDIS_URL
    client = Redis.from_url(
        url.get_secret_value() if url else settings.CELERY_BROKER_URL,
        socket_connect_timeout=2,
        socket_timeout=2,
        max_connections=40,
    )
    return GenerationLimiter(
        client,
        settings.SECRET_KEY,
        settings.GENERATION_LIMITS,
        settings.GENERATION_QUOTA_NAMESPACE,
    )


class GenerationAdmission:
    def __init__(self, request: Request, user: User | None):
        self.request = request
        self.user = user
        self.lease: GenerationLease | None = None

    def admit(self, chat_id: UUID) -> None:
        if self.lease is not None:
            return
        actor = (
            f"user:{self.user.id}"
            if self.user
            else f"guest:{self.request.state.browser_id}"
        )
        peer = self.request.client.host if self.request.client else "unknown"
        try:
            self.lease = get_generation_limiter().acquire(
                actor=actor,
                client_ip=peer,
                resource=f"chat:{chat_id}",
                authenticated=self.user is not None,
            )
        except GenerationRateLimited as error:
            raise HTTPException(
                429,
                "Generation limit reached. Try again later.",
                headers={"Retry-After": str(error.retry_after)},
            ) from None
        except (GenerationUnavailable, ValueError):
            raise HTTPException(
                503, "Generation temporarily unavailable.", headers={"Retry-After": "5"}
            ) from None

    def close(self) -> None:
        if self.lease is not None:
            self.lease.close()
