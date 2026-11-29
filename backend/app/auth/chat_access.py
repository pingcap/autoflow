from hmac import compare_digest

from app.auth.chat_engines import can_use_private_engines
from app.models import Chat, User


def can_continue_chat(chat: Chat, user: User | None, browser_id: str | None) -> bool:
    if chat.deleted_at:
        return False
    if can_use_private_engines(user):
        return True
    if chat.user_id is not None:
        return bool(
            user and user.is_active and user.is_verified and chat.user_id == user.id
        )
    # Legacy identifiers were included in shared chat responses. Only the
    # fingerprint of a new guest session can authorize guest continuations.
    return bool(
        user is None
        and browser_id
        and browser_id.startswith("h2.")
        and chat.browser_id
        and compare_digest(browser_id.encode(), chat.browser_id.encode())
    )
