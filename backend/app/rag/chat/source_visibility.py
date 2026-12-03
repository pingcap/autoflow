import json

from pydantic import TypeAdapter
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session

from app.rag.chat.public_options import public_engine_options
from app.auth.chat_engines import can_use_private_engines
from app.models import Chat, ChatMessage, User
from app.site_settings import allow_post_verification

boolean_option = TypeAdapter(bool)


def sources_visible(options) -> bool:
    try:
        if isinstance(options, str):
            options = json.loads(options)
        return isinstance(options, dict) and not boolean_option.validate_python(
            options.get("hide_sources", False)
        )
    except ValueError:
        return False


def chat_sources_visible(chat: Chat) -> bool:
    return bool(
        chat.engine
        and sources_visible(chat.engine_options)
        and sources_visible(chat.engine.engine_options)
    )


def can_read_verification(session: Session, user: User | None) -> bool:
    if not can_use_private_engines(user):
        return False
    try:
        return allow_post_verification(session, internal_evaluation=False)
    except SQLAlchemyError:
        # A policy read failure must not disclose reports or prevent reading the answer.
        return False


def message_for_reader(
    message: ChatMessage, show_sources: bool, *, show_verification: bool = False
) -> ChatMessage:
    if not show_sources:
        public_meta = dict(message.meta) if isinstance(message.meta, dict) else {}
        public_meta.pop("task_id", None)
        return message.model_copy(
            update={
                "sources": [],
                "meta": public_meta,
                "trace_url": None,
                "post_verification_result_url": None,
            }
        )
    if not show_verification and message.post_verification_result_url:
        return message.model_copy(update={"post_verification_result_url": None})
    return message


def chat_for_reader(chat: Chat) -> Chat:
    return chat.model_copy(
        update={"engine_options": public_engine_options(chat.engine_options)}
    )
