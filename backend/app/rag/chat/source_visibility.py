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
    # Graph details have a dedicated administrator endpoint with its own policy.
    fields = {}
    if message.graph_data != {}:
        fields["graph_data"] = {}
    if not show_sources:
        fields.update(sources=[], meta={}, trace_url=None)
    if message.post_verification_result_url and (
        not show_sources or not show_verification
    ):
        fields["post_verification_result_url"] = None
    return message.model_copy(update=fields) if fields else message


def chat_for_reader(chat: Chat) -> Chat:
    return chat.model_copy(
        update={
            "engine_options": public_engine_options(
                chat.engine_options, hide_sources=not chat_sources_visible(chat)
            )
        }
    )
