import json

from pydantic import TypeAdapter

from app.rag.chat.public_options import public_engine_options
from app.models import Chat, ChatMessage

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


def message_for_reader(message: ChatMessage, show_sources: bool) -> ChatMessage:
    if show_sources:
        return message
    # Keep stored citations available to administrators and for authorization.
    return message.model_copy(update={"sources": [], "trace_url": None})


def chat_for_reader(chat: Chat) -> Chat:
    return chat.model_copy(
        update={"engine_options": public_engine_options(chat.engine_options)}
    )
