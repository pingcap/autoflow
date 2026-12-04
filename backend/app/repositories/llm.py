from uuid import UUID
from app.security.provider_config import validate_provider_write
from typing import Type, Optional

from fastapi import Depends
from fastapi_pagination import Params, Page
from fastapi_pagination.ext.sqlmodel import paginate
from sqlalchemy import delete, update
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select, Session

from app.exceptions import DefaultLLMNotFound, LLMNotFound
from app.models import LLM, LLMUpdate
from app.models.chat_engine import ChatEngine
from app.models.knowledge_base import KnowledgeBase
from app.repositories.base_repo import BaseRepo
from app.repositories.provider_connection import (
    lock_model_defaults,
    record_model_action,
    record_model_creation,
    update_provider_model,
)


class LLMRepo(BaseRepo):
    model_cls: LLM

    def paginate(self, session: Session, params: Params = Depends()) -> Page[LLM]:
        query = select(LLM)
        # Make sure the default llm is always on top.
        query = query.order_by(LLM.is_default.desc(), LLM.created_at.desc())
        return paginate(session, query, params)

    def get(self, session: Session, llm_id: int) -> Optional[LLM]:
        return session.get(LLM, llm_id)

    def must_get(self, session: Session, llm_id: int) -> LLM:
        db_llm = self.get(session, llm_id)
        if db_llm is None:
            raise LLMNotFound(llm_id)
        return db_llm

    def create(self, session: Session, llm: LLM, actor_id: UUID | None = None) -> LLM:
        llm.config = validate_provider_write("llm", llm)
        # If there is no exiting model, the first model is
        # automatically set as the default model.
        if not lock_model_defaults(session, LLM):
            llm.is_default = True

        if llm.is_default:
            self._unset_default(session)

        llm.id = None
        session.add(llm)
        record_model_creation(session, llm, actor_id, llm.model_fields_set)
        session.commit()
        session.refresh(llm)

        return llm

    def update(
        self, session: Session, llm: LLM, llm_update: LLMUpdate, actor_id: UUID
    ) -> LLM:
        return update_provider_model(session, llm, llm_update, actor_id)

    # Default model

    def get_default(self, session: Session) -> Type[LLM] | None:
        stmt = (
            select(LLM)
            .where(LLM.is_default == True)
            .order_by(LLM.updated_at.desc())
            .limit(1)
        )
        return session.exec(stmt).first()

    def has_default(self, session: Session) -> bool:
        return self.get_default(session) is not None

    def must_get_default(self, session: Session) -> Type[LLM]:
        db_llm = self.get_default(session)
        if db_llm is None:
            raise DefaultLLMNotFound()
        return db_llm

    def _unset_default(self, session: Session):
        session.exec(update(LLM).values(is_default=False))

    def set_default(
        self, session: Session, llm: LLM, actor_id: UUID | None = None
    ) -> LLM:
        defaults = lock_model_defaults(session, LLM)
        if llm.id not in defaults:
            raise LLMNotFound(llm.id)
        self._unset_default(session)
        llm.is_default = True
        flag_modified(llm, "is_default")
        session.add(llm)
        record_model_action(session, llm, "set_default_model", actor_id, ["is_default"])
        session.commit()
        session.refresh(llm)
        return llm

    def delete(self, session: Session, llm: LLM, actor_id: UUID | None = None):
        model_id = llm.id
        # TODO: Support to specify a new LLM to replace the current LLM.
        session.exec(
            update(ChatEngine).where(ChatEngine.llm_id == llm.id).values(llm_id=None)
        )
        session.exec(
            update(ChatEngine)
            .where(ChatEngine.fast_llm_id == llm.id)
            .values(fast_llm_id=None)
        )
        session.exec(
            update(KnowledgeBase)
            .where(KnowledgeBase.llm_id == llm.id)
            .values(llm_id=None)
        )

        removed = session.exec(delete(LLM).where(LLM.id == model_id))
        if removed.rowcount != 1:
            session.rollback()
            raise LLMNotFound(model_id)
        record_model_action(session, llm, "delete_model", actor_id)
        session.commit()


llm_repo = LLMRepo()
