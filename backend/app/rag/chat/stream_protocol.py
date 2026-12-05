import json
from dataclasses import InitVar, dataclass

from pydantic import BaseModel

from app.models import ChatMessage, Chat
from app.rag.chat.source_visibility import (
    message_for_reader,
    chat_for_reader,
)
from app.rag.types import ChatEventType, ChatMessageSate
from app.rag.chat.public_options import chat_sources_visible


class ChatStreamPayload:
    def dump(self):
        pass


@dataclass
class ChatStreamDataPayload(ChatStreamPayload):
    chat: Chat
    user_message: ChatMessage
    assistant_message: ChatMessage

    hide_sources: InitVar[bool] = False
    show_verification: InitVar[bool] = False

    def __post_init__(self, hide_sources: bool, show_verification: bool):
        show_sources = not hide_sources and chat_sources_visible(self.chat)
        self.chat = chat_for_reader(self.chat)
        self.user_message = message_for_reader(
            self.user_message, show_sources, show_verification=show_verification
        )
        self.assistant_message = message_for_reader(
            self.assistant_message, show_sources, show_verification=show_verification
        )

    def dump(self):
        return [
            {
                "chat": self.chat.model_dump(mode="json"),
                "user_message": self.user_message.model_dump(mode="json"),
                "assistant_message": self.assistant_message.model_dump(mode="json"),
            }
        ]


@dataclass
class ChatStreamMessagePayload(ChatStreamPayload):
    state: ChatMessageSate = ChatMessageSate.TRACE
    display: str = ""
    context: dict | list | str | BaseModel | None = None
    message: str = ""

    def dump(self):
        if isinstance(self.context, list):
            context = [c.model_dump() for c in self.context]
        elif isinstance(self.context, BaseModel):
            context = self.context.model_dump()
        else:
            context = self.context

        return [
            {
                "state": self.state.name,
                "display": self.display,
                "context": context,
                "message": self.message,
            }
        ]


@dataclass
class ChatEvent:
    event_type: ChatEventType
    payload: str | ChatStreamPayload | None = None

    def encode(self, charset) -> bytes:
        body = self.payload

        if isinstance(body, ChatStreamPayload):
            body = body.dump()

        body = json.dumps(body, separators=(",", ":"))

        return f"{self.event_type.value}:{body}\n".encode(charset)
