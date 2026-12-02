from app.security.provider_config import validate_provider_write
from typing import Optional, Type

from fastapi_pagination import Params, Page
from fastapi_pagination.ext.sqlmodel import paginate
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import Session, delete, or_, select, update

from app.api.admin_routes.embedding_model.models import (
    EmbeddingModelUpdate,
    EmbeddingModelCreate,
)
from app.exceptions import (
    DefaultEmbeddingModelInUse,
    DefaultEmbeddingModelNotFound,
    EmbeddingModelInUse,
    EmbeddingModelNotFound,
)
from app.models import EmbeddingModel
from app.models.knowledge_base import KnowledgeBase
from app.repositories.base_repo import BaseRepo


class EmbeddingModelRepo(BaseRepo):
    model_cls = EmbeddingModel

    def paginate(
        self, session: Session, params: Params | None = Params()
    ) -> Page[EmbeddingModel]:
        query = select(EmbeddingModel)
        # Make sure the default model is always on top.
        query = query.order_by(
            EmbeddingModel.is_default.desc(), EmbeddingModel.created_at.desc()
        )
        return paginate(session, query, params)

    def get(self, session: Session, model_id: int) -> Optional[EmbeddingModel]:
        return session.get(EmbeddingModel, model_id)

    def must_get(self, session: Session, model_id: int) -> Type[EmbeddingModel]:
        db_embed_model = self.get(session, model_id)
        if db_embed_model is None:
            raise EmbeddingModelNotFound(model_id)
        return db_embed_model

    def _lock_model_defaults(self, session: Session) -> dict[int, bool]:
        # Both default writers acquire the catalog rows in primary key order.
        stmt = (
            select(EmbeddingModel.id, EmbeddingModel.is_default)
            .order_by(EmbeddingModel.id)
            .with_for_update()
        )
        return dict(session.exec(stmt).all())

    def create(self, session: Session, create: EmbeddingModelCreate):
        create.config = validate_provider_write("embedding", create)
        # If there is currently no model, the first model will be
        # set as the default model.
        defaults = self._lock_model_defaults(session)
        is_default = not defaults or bool(create.is_default)
        if is_default:
            self._unset_other_defaults(session, defaults)

        embed_model = EmbeddingModel(
            name=create.name,
            provider=create.provider,
            model=create.model,
            vector_dimension=create.vector_dimension,
            config=create.config,
            credentials=create.credentials,
            is_default=is_default,
        )
        session.add(embed_model)
        session.commit()
        session.refresh(embed_model)

        return embed_model

    def update(
        self,
        session: Session,
        embed_model: EmbeddingModel,
        partial_update: EmbeddingModelUpdate,
    ) -> EmbeddingModel:
        # Bind validation to the latest committed credentials under a row lock.
        session.refresh(embed_model, with_for_update=True)
        changes = partial_update.model_dump(exclude_unset=True)
        validated_config = validate_provider_write("embedding", embed_model, changes)
        if "config" in changes:
            changes["config"] = validated_config
        for field, value in changes.items():
            setattr(embed_model, field, value)
            flag_modified(embed_model, field)

        session.commit()
        session.refresh(embed_model)
        return embed_model

    def delete(self, session: Session, model: EmbeddingModel):
        model_id = model.id
        referenced = (
            select(KnowledgeBase.id)
            .where(KnowledgeBase.embedding_model_id == model_id)
            .exists()
        )
        # Legacy knowledge bases with no explicit model use the current default.
        uses_default = (
            select(KnowledgeBase.id)
            .where(KnowledgeBase.embedding_model_id.is_(None))
            .exists()
        )
        statement = (
            delete(EmbeddingModel)
            .where(
                EmbeddingModel.id == model_id,
                ~referenced,
                or_(EmbeddingModel.is_default.is_(False), ~uses_default),
            )
            .execution_options(synchronize_session=False)
        )
        try:
            removed = session.exec(statement).rowcount
            if removed != 1:
                session.rollback()
                model_exists = select(EmbeddingModel.id).where(
                    EmbeddingModel.id == model_id
                )
                if session.scalar(model_exists) is None:
                    raise EmbeddingModelNotFound(model_id)
                raise EmbeddingModelInUse(model_id)
            session.commit()
        except IntegrityError as exc:
            session.rollback()
            # A concurrent writer can acquire a foreign-key reference first.
            if exc.orig.args and exc.orig.args[0] in (1217, 1451):
                raise EmbeddingModelInUse(model_id) from None
            raise

    # Default model

    def get_default(self, session: Session) -> Type[EmbeddingModel]:
        stmt = select(EmbeddingModel).where(EmbeddingModel.is_default == True).limit(1)
        return session.exec(stmt).first()

    def has_default(self, session: Session) -> bool:
        return self.get_default(session) is not None

    def must_get_default(self, session: Session) -> Type[EmbeddingModel]:
        embed_model = self.get_default(session)
        if embed_model is None:
            raise DefaultEmbeddingModelNotFound()
        return embed_model

    def _unset_other_defaults(
        self, session: Session, defaults: dict[int, bool], keep_id: int | None = None
    ):
        displaced = [
            model_id
            for model_id, is_default in defaults.items()
            if is_default and model_id != keep_id
        ]
        if not displaced:
            return
        legacy_kb = (
            select(KnowledgeBase.id)
            .where(KnowledgeBase.embedding_model_id.is_(None))
            .limit(1)
            .with_for_update()
        )
        if session.exec(legacy_kb).first() is not None:
            session.rollback()
            raise DefaultEmbeddingModelInUse()
        session.exec(
            update(EmbeddingModel)
            .values(is_default=False)
            .where(EmbeddingModel.id.in_(displaced))
        )

    def set_default(self, session: Session, model: EmbeddingModel):
        model_id = model.id
        defaults = self._lock_model_defaults(session)
        if model_id not in defaults:
            session.rollback()
            raise EmbeddingModelNotFound(model_id)
        self._unset_other_defaults(session, defaults, keep_id=model_id)
        if not defaults[model_id]:
            model.is_default = True
            flag_modified(model, "is_default")
        session.commit()
        session.refresh(model)
        return model


embedding_model_repo = EmbeddingModelRepo()
