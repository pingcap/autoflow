from hmac import compare_digest

from app.auth.chat_engines import can_use_private_engines
from app.models import Chat, ChatVisibility, User


def user_can_use_engine(engine, user: User | None) -> bool:
    # Private engines are limited to active, verified administrators.
    return bool(
        engine
        and not engine.deleted_at
        and (engine.is_public or can_use_private_engines(user))
    )


def can_continue_chat(
    chat: Chat, user: User | None, browser_id: str | None = None
) -> bool:
    """Check whether this account or guest session owns the conversation."""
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
        and str(browser_id).startswith("h2.")
        and chat.browser_id
        and compare_digest(str(browser_id).encode(), str(chat.browser_id).encode())
    )


def user_can_edit_chat(chat: Chat, user: User | None) -> bool:
    return bool(user and can_continue_chat(chat, user))


def user_can_view_chat(
    chat: Chat, user: User | None, browser_id: str | None = None
) -> bool:
    if chat.deleted_at:
        return False
    if can_use_private_engines(user):
        return True
    if not user_can_use_engine(chat.engine, user):
        return False
    return chat.visibility == ChatVisibility.PUBLIC or can_continue_chat(
        chat, user, browser_id
    )
