import base64
import hashlib
import re
import secrets

from fastapi import Request

from app.core.config import settings


async def identify_browser(request: Request, call_next):
    cookie = request.cookies.get(settings.BROWSER_ID_COOKIE_NAME, "")
    fresh = re.fullmatch(r"v2\.[A-Za-z0-9_-]{43}", cookie) is None
    if fresh:
        cookie = "v2." + secrets.token_urlsafe(32)
    # The database stores a digest. Chat metadata never contains the bearer cookie.
    digest = hashlib.sha256(cookie.encode("ascii")).digest()
    request.state.browser_id = "h2." + base64.urlsafe_b64encode(digest).rstrip(
        b"="
    ).decode("ascii")
    response = await call_next(request)
    if fresh:
        response.set_cookie(
            settings.BROWSER_ID_COOKIE_NAME,
            cookie,
            max_age=settings.BROWSER_ID_COOKIE_MAX_AGE,
            httponly=True,
            secure=settings.SESSION_COOKIE_SECURE or request.url.scheme == "https",
            samesite="lax",
        )
    return response
