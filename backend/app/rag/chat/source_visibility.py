from app.rag.chat.public_options import chat_sources_visible, public_engine_options
from app.models import Chat, ChatMessage


def message_for_reader(message: ChatMessage, show_sources: bool) -> ChatMessage:
    if show_sources:
        return message
    return message.model_copy(
        update={"sources": [], "graph_data": None, "trace_url": None}
    )


def chat_for_reader(chat: Chat) -> Chat:
    return chat.model_copy(
        update={
            "engine_options": public_engine_options(
                chat.engine_options, hide_sources=not chat_sources_visible(chat)
            )
        }
    )
