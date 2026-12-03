from typing import Optional
from uuid import UUID
from datetime import datetime, UTC

from sqlalchemy import func
from sqlmodel import select, Session, update
from app.exceptions import ChatEngineNotFound
from fastapi_pagination import Params, Page
from fastapi_pagination.ext.sqlmodel import paginate
from sqlalchemy.orm.attributes import flag_modified

from fastapi import HTTPException
from pydantic import ValidationError
from app.models.chat_engine import ChatEngine, ChatEngineUpdate, KnowledgeBaseOption
from app.repositories.knowledge_base import knowledge_base_repo
from app.repositories.base_repo import BaseRepo
from app.staff_action import record_admin_change


class ChatEngineRepo(BaseRepo):
    model_cls = ChatEngine

    def get(
        self, session: Session, id: int, need_public: bool = False
    ) -> Optional[ChatEngine]:
        query = select(ChatEngine).where(
            ChatEngine.id == id, ChatEngine.deleted_at == None
        )
        if need_public:
            query = query.where(ChatEngine.is_public == True)
        return session.exec(query).first()

    def must_get(
        self, session: Session, id: int, need_public: bool = False
    ) -> ChatEngine:
        chat_engine = self.get(session, id, need_public)
        if chat_engine is None:
            raise ChatEngineNotFound(id)
        return chat_engine

    def paginate(
        self,
        session: Session,
        params: Params | None = Params(),
        need_public: bool = False,
    ) -> Page[ChatEngine]:
        query = select(ChatEngine).where(ChatEngine.deleted_at == None)
        if need_public:
            query = query.where(ChatEngine.is_public == True)
        # Make sure the default engine is always on top
        query = query.order_by(ChatEngine.is_default.desc(), ChatEngine.name)
        return paginate(session, query, params)

    def get_default_engine(
        self, session: Session, need_public: bool = False
    ) -> Optional[ChatEngine]:
        query = select(ChatEngine).where(
            ChatEngine.is_default == True, ChatEngine.deleted_at == None
        )
        if need_public:
            query = query.where(ChatEngine.is_public == True)
        return session.exec(query).first()

    def has_default(self, session: Session) -> bool:
        return (
            session.scalar(
                select(func.count(ChatEngine.id)).where(
                    ChatEngine.is_default == True, ChatEngine.deleted_at == None
                )
            )
            > 0
        )

    def get_engine_by_name(
        self, session: Session, name: str, need_public: bool = False
    ) -> Optional[ChatEngine]:
        query = select(ChatEngine).where(
            ChatEngine.name == name, ChatEngine.deleted_at == None
        )
        if need_public:
            query = query.where(ChatEngine.is_public == True)
        return session.exec(query).first()

    def lock_linked_knowledge_bases(self, session: Session, options: dict | None):
        if not options or options.get("knowledge_base") is None:
            return
        try:
            links = KnowledgeBaseOption.model_validate(options["knowledge_base"])
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail="Invalid knowledge base links"
            ) from exc
        knowledge_base_repo.lock_active_ids(session, links.ids())

    def _commit_change(
        self,
        session: Session,
        engine: ChatEngine,
        actor_id: UUID | None,
        action: str,
        fields: set[str],
    ) -> ChatEngine:
        session.flush()
        record_admin_change(
            session, action, engine.__tablename__, engine.id, actor_id, fields
        )
        session.commit()
        session.refresh(engine)
        return engine

    def create(
        self, session: Session, obj: ChatEngine, *, actor_id: UUID | None = None
    ):
        supplied = obj.model_fields_set & ChatEngineUpdate.model_fields.keys()
        obj.engine_options = _validate_options(obj.engine_options)
        self.lock_linked_knowledge_bases(session, obj.engine_options)
        if obj.is_default:
            session.exec(
                update(ChatEngine)
                .where(ChatEngine.id != obj.id)
                .values(is_default=False)
            )
        session.add(obj)
        return self._commit_change(
            session,
            obj,
            actor_id,
            "create_chat_engine",
            supplied,
        )

    def update(
        self,
        session: Session,
        chat_engine: ChatEngine,
        chat_engine_update: ChatEngineUpdate,
        *,
        actor_id: UUID | None = None,
    ) -> ChatEngine:
        self.lock_linked_knowledge_bases(session, chat_engine_update.engine_options)
        set_default = chat_engine_update.is_default
        if "engine_options" in chat_engine_update.model_fields_set:
            chat_engine_update.engine_options = _validate_options(
                chat_engine_update.engine_options
            )
        for field, value in chat_engine_update.model_dump(exclude_unset=True).items():
            setattr(chat_engine, field, value)
            flag_modified(chat_engine, field)

        if set_default:
            session.exec(
                update(ChatEngine)
                .where(ChatEngine.id != chat_engine.id)
                .values(is_default=False)
            )
        return self._commit_change(
            session,
            chat_engine,
            actor_id,
            "update_chat_engine",
            chat_engine_update.model_fields_set & ChatEngineUpdate.model_fields.keys(),
        )

    def delete(
        self, session: Session, chat_engine: ChatEngine, *, actor_id: UUID | None = None
    ) -> ChatEngine:
        chat_engine.deleted_at = datetime.now(UTC)
        return self._commit_change(
            session, chat_engine, actor_id, "delete_chat_engine", {"deleted_at"}
        )


chat_engine_repo = ChatEngineRepo()


def _validate_options(options):
    from app.rag.chat.config import ChatEngineConfig

    try:
        return ChatEngineConfig.model_validate(options or {}).model_dump()
    except ValidationError:
        raise HTTPException(
            400, "Invalid chat-engine configuration or unsafe prompt template"
        ) from None
