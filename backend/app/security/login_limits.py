"""Bound password verification across API replicas before checking credentials."""

import asyncio
import hashlib
import hmac
import ipaddress
import logging
from functools import lru_cache
from collections.abc import AsyncIterator

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from redis import Redis
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.logger import PASSWORD_LOGIN_EVENT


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


def login_ref(kind: str, identity: str) -> str:
    data = f"autoflow-login-v1\0{kind}:{identity}".encode()
    return hmac.new(settings.SECRET_KEY.encode(), data, hashlib.sha256).hexdigest()


def reserve_login(account: str, peer: str) -> None:
    try:
        retry = get_login_redis().eval(
            RESERVE,
            2,
            "af:login:{autoflow}:v1:account:" + login_ref("account", account),
            "af:login:{autoflow}:v1:ip:" + login_ref("ip", ip_bucket(peer)),
            10,
            60,
        )
    except (RedisError, ValueError):
        raise HTTPException(
            503, "Login temporarily unavailable.", headers={"Retry-After": "5"}
        ) from None
    if retry:
        raise HTTPException(
            429, "Too many login attempts.", headers={"Retry-After": str(retry)}
        )


async def admit_password_login(request: Request) -> AsyncIterator[None]:
    # FastAPI Users also mounts logout on this router. Logout must always work.
    if request.scope["route"].name != "auth:database.login":
        yield
        return
    form = await request.form()
    raw = form.get("username")
    account = raw.strip().casefold() if isinstance(raw, str) and len(raw) <= 320 else ""
    # The ASGI server resolves forwarded addresses only from its trusted proxies.
    peer = request.client.host if request.client else "unknown"
    status = 500
    try:
        await run_in_threadpool(reserve_login, account, peer)
        yield
        status = 204
    except HTTPException as exc:
        status = exc.status_code
        raise
    except RequestValidationError:
        status = 422
        raise
    except asyncio.CancelledError:
        status = 499
        raise
    finally:
        account_ref = login_ref("account", account)
        source_ref = login_ref("ip", ip_bucket(peer))
        logger.log(
            logging.WARNING if status >= 500 else logging.INFO,
            PASSWORD_LOGIN_EVENT,
            status,
            account_ref,
            source_ref,
            extra={
                "event": "password_login",
                "status": status,
                "account_ref": account_ref,
                "source_ref": source_ref,
            },
        )
