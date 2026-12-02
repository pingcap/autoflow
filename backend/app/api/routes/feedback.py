from fastapi import APIRouter, HTTPException, Header, Request
from http import HTTPStatus
from pydantic import BaseModel, Field

from app.auth.chat_access import can_continue_chat
from app.rag.chat.chat_service import user_can_view_chat
from app.api.deps import SessionDep, OptionalUserDep
from app.models import FeedbackType, Feedback
from app.repositories import chat_repo
from app.security.chat_origin import chat_origin

router = APIRouter()


class FeedbackRequest(BaseModel):
    feedback_type: FeedbackType
    comment: str = Field(max_length=500)


@router.post(
    "/chat-messages/{chat_message_id}/feedback", status_code=HTTPStatus.CREATED
)
def feedback(
    http_request: Request,
    session: SessionDep,
    user: OptionalUserDep,
    chat_message_id: int,
    request: FeedbackRequest,
    origin: str = Header(None),
    referer: str = Header(None),
):
    chat_message = chat_repo.get_message(session, chat_message_id)
    if (
        not chat_message
        or not user_can_view_chat(
            chat_message.chat, user, http_request.state.browser_id
        )
        or not can_continue_chat(chat_message.chat, user, http_request.state.browser_id)
    ):
        raise HTTPException(
            status_code=HTTPStatus.NOT_FOUND, detail="Chat message not found"
        )
    source = origin or referer
    feedback = Feedback(
        feedback_type=request.feedback_type,
        comment=request.comment,
        chat_message_id=chat_message_id,
        chat_id=chat_message.chat_id,
        user_id=user.id if user else None,
        origin=chat_origin(source) if source else None,
    )
    session.add(feedback)
    session.commit()
    return
