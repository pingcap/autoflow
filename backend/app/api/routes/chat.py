import logging
from uuid import UUID
from typing import List, Optional, Annotated, Literal
from http import HTTPStatus

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)
from fastapi import Header, APIRouter, Depends, HTTPException, Request, Response, Query
from app.utils.chat_streaming import ChatStreamingResponse
from fastapi_pagination import Params, Page
from llama_index.core.base.llms.types import ChatMessage, MessageRole

from app.security.chat_origin import chat_origin
from app.security.generation import GenerationAdmission
from app.auth.chat_access import can_continue_chat
from app.api.deps import (
    SessionDep,
    OptionalUserDep,
    CurrentUserDep,
    CurrentSuperuserDep,
)
from app.rag.chat.source_visibility import (
    can_read_verification,
    chat_sources_visible,
    message_for_reader,
    chat_for_reader,
)
from app.rag.chat.chat_flow import ChatFlow
from app.rag.retrievers.knowledge_graph.schema import KnowledgeGraphRetrievalResult
from app.repositories import chat_repo
from app.models import Chat, ChatUpdate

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


class ClientChatMessage(BaseModel):
    role: Literal["user", "assistant"] = "user"
    content: str = Field(min_length=1, max_length=20_000)

    @model_validator(mode="before")
    @classmethod
    def read_text_blocks(cls, value):
        # LlamaIndex serializes text messages as blocks. Only their text and
        # role go into the conversation, just as with the plain text format.
        if not isinstance(value, dict) or isinstance(value.get("content"), str):
            return value
        blocks = value.get("content", value.get("blocks"))
        if isinstance(blocks, list) and all(
            isinstance(block, dict)
            and block.get("block_type") == "text"
            and isinstance(block.get("text"), str)
            for block in blocks
        ):
            return {**value, "content": "\n".join(block["text"] for block in blocks)}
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
    admission = GenerationAdmission(request, user)
    streaming = False
    try:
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
            on_authorized=admission.admit,
        )

        if chat_request.stream:
            result = ChatStreamingResponse(
                chat_flow.chat(),
                on_close=admission.close,
                media_type="text/event-stream",
                headers={
                    "X-Content-Type-Options": "nosniff",
                },
            )
            streaming = True
            return result
        return get_final_chat_result(chat_flow.chat())
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()
    finally:
        if not streaming:
            admission.close()


@router.get("/chats")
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
        and can_read_verification(session, user)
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
    session: SessionDep, user: CurrentUserDep, chat_id: UUID, chat_update: ChatUpdate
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

        if not chat_sources_visible(chat_message.chat):
            raise HTTPException(
                status_code=HTTPStatus.NOT_FOUND, detail="Stored graph is unavailable"
            )

        result = get_chat_message_subgraph(session, chat_message, user)
        return result.model_dump(exclude_none=True)
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.exception(e, exc_info=True)
        raise InternalServerError()


def recommendation_message(request, session, user, message_id, shared_chat_id):
    message = chat_repo.get_message(session, message_id)
    if message is not None and user_can_view_chat(
        message.chat, user, request.state.browser_id
    ):
        can_generate = can_continue_chat(message.chat, user, request.state.browser_id)
        if can_generate or (
            shared_chat_id is not None and shared_chat_id == message.chat_id
        ):
            return message, can_generate
    raise HTTPException(status_code=404, detail="Message not found")


@router.get("/chat-messages/{chat_message_id}/recommended-questions")
def get_recommended_questions(
    request: Request,
    response: Response,
    session: SessionDep,
    user: OptionalUserDep,
    chat_message_id: int,
    shared_chat_id: Annotated[UUID | None, Header(alias="X-Chat-Id")] = None,
) -> List[str]:
    response.headers["Cache-Control"] = "private, no-store"
    _, can_generate = recommendation_message(
        request, session, user, chat_message_id, shared_chat_id
    )
    questions = read_chat_message_recommend_questions(session, chat_message_id)
    if can_generate and questions is None:
        response.headers["X-Recommendations-Cache"] = "miss"
    return questions or []


@router.post("/chat-messages/{chat_message_id}/recommended-questions")
def refresh_recommended_questions(
    request: Request,
    response: Response,
    session: SessionDep,
    user: OptionalUserDep,
    chat_message_id: int,
    refresh: bool = True,
    shared_chat_id: Annotated[UUID | None, Header(alias="X-Chat-Id")] = None,
) -> List[str]:
    response.headers["Cache-Control"] = "private, no-store"
    message, can_generate = recommendation_message(
        request, session, user, chat_message_id, shared_chat_id
    )
    if not can_generate:
        if refresh:
            raise HTTPException(status_code=403, detail="Access denied")
        return read_chat_message_recommend_questions(session, chat_message_id) or []
    admission = GenerationAdmission(request, user)
    try:
        return get_chat_message_recommend_questions(
            session,
            message,
            user,
            refresh=refresh,
            on_authorized=lambda: admission.admit(message.chat_id),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e, exc_info=True)
        raise InternalServerError()
    finally:
        admission.close()
