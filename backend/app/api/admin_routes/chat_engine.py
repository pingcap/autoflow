from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi_pagination import Params, Page

from app.api.deps import SessionDep, CurrentSuperuserDep
from app.exceptions import DefaultChatEngineCannotBeDeleted
from app.rag.chat.config import ChatEngineConfig
from app.repositories import chat_engine_repo
from app.models import ChatEngine, ChatEngineUpdate
from app.models.chat_engine import ChatEngineOptionsPatch
from app.security.verification_credentials import (
    TOKEN,
    SEALED_TOKEN,
    VerificationCredentialError,
    stored_options,
)


def private_response(response: Response):
    response.headers["Cache-Control"] = "private, no-store"


router = APIRouter(dependencies=[Depends(private_response)])


def admin_engine(engine: ChatEngine) -> ChatEngine:
    try:
        options = stored_options(engine.engine_options)
    except VerificationCredentialError as error:
        raise HTTPException(409, str(error)) from None
    legacy = options.pop(TOKEN, None)
    encrypted = options.pop(SEALED_TOKEN, None)
    options["post_verification_token_configured"] = bool(legacy or encrypted)
    return engine.model_copy(update={"engine_options": options})


@router.get("/admin/chat-engines")
def list_chat_engines(
    db_session: SessionDep,
    user: CurrentSuperuserDep,
    params: Params = Depends(),
) -> Page[ChatEngine]:
    page = chat_engine_repo.paginate(db_session, params)
    return page.model_copy(
        update={"items": [admin_engine(item) for item in page.items]}
    )


@router.post("/admin/chat-engines")
def create_chat_engine(
    db_session: SessionDep,
    user: CurrentSuperuserDep,
    chat_engine: ChatEngine,
) -> ChatEngine:
    return admin_engine(
        chat_engine_repo.create(db_session, chat_engine, actor_id=user.id)
    )


@router.get("/admin/chat-engines/{chat_engine_id}")
def get_chat_engine(
    db_session: SessionDep,
    user: CurrentSuperuserDep,
    chat_engine_id: int,
) -> ChatEngine:
    return admin_engine(chat_engine_repo.must_get(db_session, chat_engine_id))


@router.put("/admin/chat-engines/{chat_engine_id}")
def update_chat_engine(
    db_session: SessionDep,
    user: CurrentSuperuserDep,
    chat_engine_id: int,
    update: ChatEngineUpdate,
) -> ChatEngine:
    chat_engine = chat_engine_repo.must_get(db_session, chat_engine_id)
    return admin_engine(
        chat_engine_repo.update(db_session, chat_engine, update, actor_id=user.id)
    )


@router.patch("/admin/chat-engines/{chat_engine_id}/options")
def patch_chat_engine_options(
    db_session: SessionDep,
    user: CurrentSuperuserDep,
    chat_engine_id: int,
    patch: ChatEngineOptionsPatch,
) -> ChatEngine:
    engine = chat_engine_repo.must_get(db_session, chat_engine_id)
    update = ChatEngineUpdate(engine_options=patch.options)
    return admin_engine(
        chat_engine_repo.update(
            db_session,
            engine,
            update,
            actor_id=user.id,
            options_patch=patch,
        )
    )


@router.delete("/admin/chat-engines/{chat_engine_id}")
def delete_chat_engine(
    db_session: SessionDep,
    user: CurrentSuperuserDep,
    chat_engine_id: int,
) -> ChatEngine:
    chat_engine = chat_engine_repo.must_get(db_session, chat_engine_id)
    if chat_engine.is_default:
        raise DefaultChatEngineCannotBeDeleted(chat_engine_id)
    return admin_engine(
        chat_engine_repo.delete(db_session, chat_engine, actor_id=user.id)
    )


@router.get(
    "/admin/chat-engines-default-config",
    response_model_exclude={"post_verification_token"},
)
def get_default_config(
    db_session: SessionDep, user: CurrentSuperuserDep
) -> ChatEngineConfig:
    return ChatEngineConfig()
