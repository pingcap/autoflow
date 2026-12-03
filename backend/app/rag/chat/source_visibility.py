from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session

from app.auth.chat_engines import can_use_private_engines
from app.models import Chat, ChatMessage, User
from app.rag.chat.public_options import chat_sources_visible, public_engine_options
from app.site_settings import allow_post_verification


def can_read_verification(
    session: Session, user: User | None, *, api_key_id: int | None
) -> bool:
    if api_key_id is not None or not can_use_private_engines(user):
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
                "graph_data": None,
                "trace_url": None,
                "post_verification_result_url": None,
            }
        )
    if not show_verification and message.post_verification_result_url:
        return message.model_copy(update={"post_verification_result_url": None})
    return message


def chat_for_reader(chat: Chat) -> Chat:
    return chat.model_copy(
        update={
            "engine_options": public_engine_options(
                chat.engine_options, hide_sources=not chat_sources_visible(chat)
            )
        }
    )
