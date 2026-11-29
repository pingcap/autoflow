"""Issue expiring guest credentials independently of the identifiers stored in chats."""

import base64
import hashlib
import hmac
import re
import secrets
import time

from fastapi import Request

from app.core.config import settings


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _sign(browser_id: str, issued: int, secret: str) -> str:
    payload = f"v3.{browser_id}.{issued}"
    signature = hmac.digest(
        secret.encode(), b"autoflow-guest:" + payload.encode(), "sha256"
    )
    return f"{payload}.{_encode(signature)}"


def create_browser_session(secret: str, now: int | None = None) -> tuple[str, str]:
    browser_id = "h2." + secrets.token_urlsafe(32)
    return browser_id, _sign(
        browser_id, int(time.time()) if now is None else now, secret
    )


def verify_browser_session(
    cookie: str | None, secret: str, max_age: int, now: int | None = None
) -> str | None:
    if not cookie or len(cookie) > 128:
        return None
    match = re.fullmatch(
        r"v3\.(h2\.[A-Za-z0-9_-]{43})\.([0-9]{1,12})\.[A-Za-z0-9_-]{43}", cookie
    )
    if match is None:
        return None
    browser_id, issued_text = match.groups()
    issued = int(issued_text)
    current = int(time.time()) if now is None else now
    if issued > current + 60 or current - issued >= max_age:
        return None
    if hmac.compare_digest(cookie, _sign(browser_id, issued, secret)):
        return browser_id
    return None


async def identify_browser(request: Request, call_next):
    cookie = request.cookies.get(settings.BROWSER_ID_COOKIE_NAME)
    secret = settings.SECRET_KEY.get_secret_value()
    max_age = settings.BROWSER_ID_COOKIE_MAX_AGE
    now = int(time.time())
    browser_id = verify_browser_session(cookie, secret, max_age, now)
    replacement = None
    if browser_id is None:
        started = settings.BROWSER_V2_MIGRATION_STARTED_AT
        if (
            started is not None
            and started <= now < started + max_age
            and cookie
            and re.fullmatch(r"v2\.[A-Za-z0-9_-]{43}", cookie)
        ):
            # Main stored this digest. Bind it to the authentic legacy bearer for
            # one bounded migration window, including across server restarts.
            browser_id = "h2." + _encode(
                hashlib.sha256(cookie.encode("ascii")).digest()
            )
            replacement = _sign(browser_id, started, secret)
            max_age = started + max_age - now
        else:
            browser_id, replacement = create_browser_session(secret, now)
    request.state.browser_id = browser_id
    response = await call_next(request)
    if replacement is not None:
        response.set_cookie(
            settings.BROWSER_ID_COOKIE_NAME,
            replacement,
            max_age=max_age,
            secure=settings.SESSION_COOKIE_SECURE or request.url.scheme == "https",
            httponly=True,
            samesite="lax",
        )
    response.headers["Cache-Control"] = "private, no-store"
    return response
