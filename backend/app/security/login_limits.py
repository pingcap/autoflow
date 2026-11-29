"""Bound password verification across API replicas before checking credentials."""

import hashlib
import hmac

from fastapi import HTTPException, Request
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.security.generation import client_ip, get_quota_redis
from app.security.generation_limits import ip_bucket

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
    secret = settings.SECRET_KEY.get_secret_value().encode()
    prefix = "af:login:{" + settings.GENERATION_QUOTA_NAMESPACE + "}:v1:"

    def key(kind: str, identity: str) -> str:
        data = f"autoflow-login-v1\0{kind}:{identity}".encode()
        return prefix + kind + ":" + hmac.new(secret, data, hashlib.sha256).hexdigest()

    try:
        retry = get_quota_redis().eval(
            RESERVE, 2, key("account", account), key("ip", ip_bucket(peer)), 10, 60
        )
    except RedisError:
        raise HTTPException(
            503, "Login temporarily unavailable.", headers={"Retry-After": "5"}
        ) from None
    if retry:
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
    peer = client_ip(request, settings.GENERATION_TRUSTED_PROXY_CIDRS)
    await run_in_threadpool(reserve_login, account, peer)
