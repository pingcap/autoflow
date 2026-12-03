from app.security.audit import data_read
from app.auth.chat_access import user_can_use_engine
from app.rag.chat.public_options import chat_sources_visible
import logging
from uuid import UUID
from typing import List, Optional, Annotated, Literal
from http import HTTPStatus

from pydantic import (
    BaseModel,
    ConfigDict,
    field_validator,
    model_validator,
    Field,
)
from fastapi import Header, APIRouter, Depends, HTTPException, Request, Response, Query
from app.core.config import settings
from app.security.chat_origin import chat_origin
from app.security.generation import (
    GenerationScope,
    GenerationIterator,
    GenerationStreamingResponse,
)
from fastapi_pagination import Params, Page
from llama_index.core.base.llms.types import ChatMessage, MessageRole

from app.auth.chat_access import can_continue_chat
from app.api.deps import (
    SessionDep,
    OptionalUserDep,
    CurrentUserDep,
    CurrentSuperuserDep,
)
from app.rag.chat.source_visibility import (
    can_read_verification,
    message_for_reader,
    chat_for_reader,
)
from app.rag.chat.chat_flow import ChatFlow
from app.rag.retrievers.knowledge_graph.schema import KnowledgeGraphRetrievalResult
from app.repositories import chat_repo

from app.rag.chat.chat_service import get_final_chat_result
from app.models import Chat, ChatUpdate, ChatFilters
from app.rag.chat.chat_service import (
    user_can_view_chat,
    user_can_edit_chat,
    get_chat_message_subgraph,
    get_chat_message_recommend_questions,
    read_chat_message_recommend_questions,
)
from app.exceptions import InternalServerError

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/chat-challenge")
def chat_challenge(response: Response, user: OptionalUserDep):
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["Vary"] = "Cookie, Authorization"
    config = settings.CHAT_RECAPTCHA
    if user is not None or config is None:
        return {"mode": "off"}
    return {"mode": config.mode, "site_key": config.site_key}


class ClientChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"] = "user"
    content: str = Field(min_length=1, max_length=20_000)

    @model_validator(mode="before")
    @classmethod
    def read_text_blocks(cls, value):
        # LlamaIndex serializes text messages as blocks. Only their text and
        # role go into the conversation, just as with the plain text format.
        if not isinstance(value, dict):
            return value
        if value.get("additional_kwargs") == {}:
            value = {key: v for key, v in value.items() if key != "additional_kwargs"}
        if isinstance(value.get("content"), str):
            return value
        blocks = value.get("content", value.get("blocks"))
        if isinstance(blocks, list) and all(
            isinstance(block, dict)
            and block.get("block_type") == "text"
            and isinstance(block.get("text"), str)
            for block in blocks
        ):
            return {
                **{key: v for key, v in value.items() if key != "blocks"},
                "content": "\n".join(block["text"] for block in blocks),
            }
        return value

    @field_validator("content")
    @classmethod
    def fits_database_text(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 65_535:
            raise ValueError("message content exceeds 65535 UTF-8 bytes")
        return value


class ChatRequest(BaseModel):
    messages: List[ClientChatMessage] = Field(
        min_length=1,
        max_length=20,
        description=(
            "Send up to 20 messages with at most 40,000 characters in total. "
            "The last user message starts the turn. On a new chat, preceding messages "
            "are saved as caller-supplied user context. With chat_id, saved history is used."
        ),
    )
    chat_engine: str = Field(default="default", min_length=1, max_length=100)
    chat_id: Optional[UUID] = None
    stream: bool = True

    @field_validator("messages")
    @classmethod
    def check_messages(
        cls, messages: List[ClientChatMessage]
    ) -> List[ClientChatMessage]:
        if sum(len(message.content) for message in messages) > 40_000:
            raise ValueError("total message content cannot exceed 40000 characters")
        if messages[-1].role != MessageRole.USER:
            raise ValueError("last message must be from user")
        return messages


@router.post("/chats")
def chats(
    request: Request,
    session: SessionDep,
    user: OptionalUserDep,
    chat_request: ChatRequest,
):
    origin = chat_origin(
        request.headers.get("Origin") or request.headers.get("Referer")
    )
    browser_id = request.state.browser_id
    generation = GenerationScope(
        request, user, f"chat:{chat_request.chat_id}" if chat_request.chat_id else None
    )
    transferred = False
    try:
        with generation.activate():
            chat_flow = ChatFlow(
                db_session=session,
                user=user,
                browser_id=browser_id,
                origin=origin,
                chat_id=chat_request.chat_id,
                chat_messages=[
                    ChatMessage(role=m.role, content=m.content)
                    for m in chat_request.messages
                ],
                engine_name=getattr(
                    request.state, "api_key_engine_name", chat_request.chat_engine
                ),
                api_key_id=getattr(request.state, "api_key_id", None),
                allowed_engine_ids=getattr(request.state, "api_key_engine_ids", None),
                on_authorized=generation.admit,
            )

        iterator = GenerationIterator(chat_flow.chat(), generation)
        if chat_request.stream:
            response = GenerationStreamingResponse(
                iterator,
                media_type="text/event-stream",
                headers={
                    "X-Content-Type-Options": "nosniff",
                },
            )
            transferred = True
            return response
        else:
            try:
                return get_final_chat_result(iterator)
            finally:
                iterator.close()
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error("Chat initialization failed (%s)", type(e).__name__)
        raise InternalServerError()
    finally:
        if not transferred:
            generation.close()


@router.get("/chats")
@data_read
def list_chats(
    request: Request,
    response: Response,
    session: SessionDep,
    user: OptionalUserDep,
    filters: Annotated[ChatFilters, Query()],
    params: Params = Depends(),
) -> Page[Chat]:
    response.headers["Cache-Control"] = "private, no-store"
    browser_id = request.state.browser_id
    page = chat_repo.paginate(session, user, browser_id, filters, params)
    return page.model_copy(
        update={"items": [chat_for_reader(chat) for chat in page.items]}
    )


@router.get("/chats/{chat_id}")
@data_read
def get_chat(
    request: Request,
    response: Response,
    session: SessionDep,
    user: OptionalUserDep,
    chat_id: UUID,
):
    response.headers["Cache-Control"] = "private, no-store"
    chat = chat_repo.must_get(session, chat_id)

    if not user_can_view_chat(chat, user, request.state.browser_id):
        raise HTTPException(status_code=HTTPStatus.FORBIDDEN, detail="Access denied")

    show_sources = chat_sources_visible(chat)
    messages = chat_repo.get_messages(session, chat)
    show_verification = (
        show_sources
        and any(m.post_verification_result_url for m in messages)
        and can_read_verification(
            session, user, api_key_id=getattr(request.state, "api_key_id", None)
        )
    )
    return {
        "chat": chat_for_reader(chat),
        "can_continue": can_continue_chat(chat, user, request.state.browser_id),
        "messages": [
            message_for_reader(m, show_sources, show_verification=show_verification)
            for m in messages
        ],
    }


@router.put("/chats/{chat_id}")
def update_chat(
    session: SessionDep,
    user: CurrentUserDep,
    chat_id: UUID,
    chat_update: ChatUpdate,
):
    try:
        chat = chat_repo.must_get(session, chat_id)

        if not user_can_edit_chat(chat, user):
            raise HTTPException(
                status_code=HTTPStatus.FORBIDDEN, detail="Access denied"
            )

        return chat_for_reader(chat_repo.update(session, chat, chat_update))
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.exception(e, exc_info=True)
        raise InternalServerError()


@router.delete("/chats/{chat_id}")
def delete_chat(session: SessionDep, user: CurrentUserDep, chat_id: UUID):
    try:
        chat = chat_repo.must_get(session, chat_id)

        if not user_can_edit_chat(chat, user):
            raise HTTPException(
                status_code=HTTPStatus.FORBIDDEN, detail="Access denied"
            )

        return chat_repo.delete(session, chat)
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.exception(e, exc_info=True)
        raise InternalServerError()


@router.get(
    "/chat-messages/{chat_message_id}/subgraph",
    response_model=KnowledgeGraphRetrievalResult,
)
@data_read
def get_chat_subgraph(
    request: Request,
    response: Response,
    session: SessionDep,
    user: CurrentSuperuserDep,
    chat_message_id: int,
):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        chat_message = chat_repo.must_get_message(session, chat_message_id)

        if not user_can_view_chat(chat_message.chat, user, request.state.browser_id):
            raise HTTPException(
                status_code=HTTPStatus.FORBIDDEN, detail="Access denied"
            )

        if not user_can_use_engine(chat_message.chat.engine, user):
            raise HTTPException(status_code=404, detail="Chat engine not found")
        if not chat_sources_visible(chat_message.chat):
            raise HTTPException(status_code=404, detail="Sources are hidden")
        result = get_chat_message_subgraph(session, chat_message, user)
        return result.model_dump(exclude_none=True)
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.exception(e, exc_info=True)
        raise InternalServerError()


@router.get("/chat-messages/{chat_message_id}/recommended-questions")
@data_read
def get_recommended_questions(
    request: Request,
    response: Response,
    session: SessionDep,
    user: OptionalUserDep,
    chat_message_id: int,
    shared_chat_id: Annotated[UUID | None, Header(alias="X-Chat-Id")] = None,
) -> List[str]:
    response.headers["Cache-Control"] = "private, no-store"
    try:
        chat_message = chat_repo.get_message(session, chat_message_id)
        if chat_message is None or not user_can_view_chat(
            chat_message.chat, user, request.state.browser_id
        ):
            raise HTTPException(status_code=404, detail="Message not found")

        if not user_can_use_engine(chat_message.chat.engine, user):
            raise HTTPException(status_code=404, detail="Message not found")
        if (
            not can_continue_chat(chat_message.chat, user, request.state.browser_id)
            and shared_chat_id != chat_message.chat_id
        ):
            raise HTTPException(status_code=404, detail="Message not found")
        return read_chat_message_recommend_questions(session, chat_message_id) or []
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.exception(e, exc_info=True)
        raise InternalServerError()


@router.post("/chat-messages/{chat_message_id}/recommended-questions")
def refresh_recommended_questions(
    request: Request,
    response: Response,
    session: SessionDep,
    user: OptionalUserDep,
    chat_message_id: int,
    refresh: bool = Query(default=True),
) -> List[str]:
    response.headers["Cache-Control"] = "private, no-store"
    try:
        chat_message = chat_repo.must_get_message(session, chat_message_id)

        if not user_can_view_chat(chat_message.chat, user, request.state.browser_id):
            raise HTTPException(
                status_code=HTTPStatus.FORBIDDEN, detail="Access denied"
            )
        if not user_can_use_engine(chat_message.chat.engine, user):
            raise HTTPException(status_code=404, detail="Chat engine not found")
        if not can_continue_chat(chat_message.chat, user, request.state.browser_id):
            if refresh:
                raise HTTPException(
                    status_code=HTTPStatus.FORBIDDEN, detail="Access denied"
                )
            return read_chat_message_recommend_questions(session, chat_message_id) or []
        generation = GenerationScope(request, user, f"chat:{chat_message.chat_id}")
        try:
            with generation.activate():
                return get_chat_message_recommend_questions(
                    session,
                    chat_message,
                    user,
                    allow_generate=True,
                    refresh=refresh,
                    on_authorized=generation.admit,
                )
        finally:
            generation.close()
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.exception(e, exc_info=True)
        raise InternalServerError()
