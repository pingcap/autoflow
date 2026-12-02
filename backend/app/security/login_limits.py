"""Bound password verification across API replicas before checking credentials."""

import hashlib
import hmac
import ipaddress
import logging
from functools import lru_cache

from fastapi import HTTPException, Request
from redis import Redis
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from app.core.config import settings


logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_login_redis() -> Redis:
    url = settings.LOGIN_REDIS_URL
    return Redis.from_url(
        url.get_secret_value() if url else settings.CELERY_BROKER_URL,
        socket_connect_timeout=2,
        socket_timeout=2,
        max_connections=40,
    )


def ip_bucket(peer: str) -> str:
    try:
        address = ipaddress.ip_address(peer)
    except ValueError:
        return "unknown"
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped:
            return str(address.ipv4_mapped)
        return str(ipaddress.ip_network(f"{address}/64", strict=False))
    return str(address)


# Both keys share a cluster slot. Each expires one minute after its first use.
# Rejected attempts neither charge the other bucket nor prolong the wait.
RESERVE = """
local retry = 0
for i=1,2 do
    if tonumber(redis.call('GET', KEYS[i]) or 0) >= tonumber(ARGV[i]) then
        retry = math.max(retry, redis.call('PTTL', KEYS[i]), 1)
    end
end
if retry > 0 then return math.ceil(retry / 1000) end
for i=1,2 do
    if redis.call('INCR', KEYS[i]) == 1 then redis.call('PEXPIRE', KEYS[i], 60000) end
end
return 0
"""


def reserve_login(account: str, peer: str) -> None:
    secret = settings.SECRET_KEY.encode()
    prefix = "af:login:{autoflow}:v1:"

    def key(kind: str, identity: str) -> str:
        data = f"autoflow-login-v1\0{kind}:{identity}".encode()
        return prefix + kind + ":" + hmac.new(secret, data, hashlib.sha256).hexdigest()

    try:
        retry = get_login_redis().eval(
            RESERVE, 2, key("account", account), key("ip", ip_bucket(peer)), 10, 60
        )
    except (RedisError, ValueError):
        logger.warning(
            "Password login admission unavailable",
            extra={"event": "login_store_unavailable"},
        )
        raise HTTPException(
            503, "Login temporarily unavailable.", headers={"Retry-After": "5"}
        ) from None
    if retry:
        logger.info("Password login throttled", extra={"event": "login_throttled"})
        raise HTTPException(
            429, "Too many login attempts.", headers={"Retry-After": str(retry)}
        )


async def admit_password_login(request: Request) -> None:
    # FastAPI Users also mounts logout on this router. Logout must always work.
    if request.scope["route"].name != "auth:database.login":
        return
    form = await request.form()
    raw = form.get("username")
    account = raw.strip().casefold() if isinstance(raw, str) and len(raw) <= 320 else ""
    # The ASGI server resolves forwarded addresses only from its trusted proxies.
    peer = request.client.host if request.client else "unknown"
    await run_in_threadpool(reserve_login, account, peer)
