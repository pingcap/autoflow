from typing import List, Optional, Type
from datetime import datetime, UTC
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.orm import lazyload
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import SQLModel, select, Session, func, update
from fastapi_pagination import Params, Page
from fastapi_pagination.ext.sqlmodel import paginate

from app.api.admin_routes.models import ChatEngineDescriptor
from app.api.admin_routes.knowledge_base.models import (
    VectorIndexError,
    KGIndexError,
    KnowledgeBaseUpdate,
)
from app.exceptions import KBDataSourceNotFound, KBNotFound, KBIsUsedByChatEngines
from app.models import (
    KnowledgeBase,
    Document,
    DocIndexTaskStatus,
    KgIndexStatus,
    KnowledgeBaseDataSource,
)
from app.models.chat_engine import ChatEngine, KnowledgeBaseOption
from app.models.chunk import get_kb_chunk_model
from app.models.data_source import DataSource
from app.models.knowledge_base import (
    ChunkingMode,
    IndexMethod,
    PendingDataSourceRemoval,
)
from app.repositories.base_repo import BaseRepo
from app.repositories.chunk import ChunkRepo
from app.repositories.graph import get_kb_graph_repo
from app.staff_action import record_admin_change


def _update_history(values: dict) -> dict:
    # Names, descriptions and splitter settings may contain user-supplied text.
    summary = {}
    if "description" in values:
        summary["has_description"] = bool(values["description"])
    if "chunking_config" in values:
        config = values["chunking_config"]
        mode = (
            config.get("mode", ChunkingMode.GENERAL)
            if isinstance(config, dict)
            else None
        )
        summary["chunking_mode"] = mode if mode in tuple(ChunkingMode) else None
    return summary


class KnowledgeBaseRepo(BaseRepo):
    model_cls = KnowledgeBase

    def paginate(
        self,
        session: Session,
        params: Params | None = Params(),
        *,
        created_by: UUID | None = None,
    ) -> Page[KnowledgeBase]:
        query = (
            select(KnowledgeBase)
            .where(KnowledgeBase.deleted_at == None)
            .order_by(KnowledgeBase.created_at.desc())
        )
        if created_by is not None:
            query = query.where(KnowledgeBase.created_by == created_by)
        return paginate(session, query, params)

    def get(
        self,
        session: Session,
        knowledge_base_id: int,
        show_soft_deleted: bool = False,
        *,
        created_by: UUID | None = None,
    ) -> Optional[KnowledgeBase]:
        stmt = select(KnowledgeBase).where(KnowledgeBase.id == knowledge_base_id)

        if created_by is not None:
            stmt = stmt.where(KnowledgeBase.created_by == created_by)
        if not show_soft_deleted:
            stmt = stmt.where(KnowledgeBase.deleted_at == None)

        return session.exec(stmt).first()

    def must_get(
        self,
        session: Session,
        knowledge_base_id: int,
        show_soft_deleted: bool = False,
        *,
        created_by: UUID | None = None,
    ) -> KnowledgeBase:
        kb = self.get(
            session, knowledge_base_id, show_soft_deleted, created_by=created_by
        )
        if kb is None:
            raise KBNotFound(knowledge_base_id)
        return kb

    def get_by_ids(
        self, session: Session, knowledge_base_ids: List[int]
    ) -> List[KnowledgeBase]:
        return session.exec(
            select(KnowledgeBase).where(
                KnowledgeBase.id.in_(knowledge_base_ids),
                KnowledgeBase.deleted_at.is_(None),
            )
        ).all()

    def create(self, session: Session, obj: KnowledgeBase) -> KnowledgeBase:
        session.add(obj)
        session.flush()
        entry = record_admin_change(
            session,
            "create_knowledge_base",
            obj.__tablename__,
            obj.id,
            obj.created_by,
            obj.model_fields_set
            & {
                "name",
                "description",
                "index_methods",
                "llm_id",
                "embedding_model_id",
                "chunking_config",
            },
        )
        entry.knowledge_base_id = obj.id
        entry.after = {
            "actor_id": entry.actor_id,
            "active": True,
            "data_source_count": len(obj.data_sources),
        }
        session.commit()
        session.refresh(obj)
        return obj

    def update(
        self,
        session: Session,
        knowledge_base: KnowledgeBase,
        partial_update: KnowledgeBaseUpdate,
        *,
        actor_id: UUID | None = None,
    ) -> KnowledgeBase:
        # Re-read the current row under lock so the history matches the change,
        # including when another editor has updated or retired this KB.
        kb = session.exec(
            select(KnowledgeBase)
            .options(lazyload("*"))
            .where(
                KnowledgeBase.id == knowledge_base.id,
                KnowledgeBase.deleted_at.is_(None),
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        ).first()
        if kb is None:
            raise KBNotFound(knowledge_base.id)
        changes = {
            field: value
            for field, value in partial_update.model_dump(exclude_unset=True).items()
            if getattr(kb, field) != value
        }
        if changes:
            previous = {field: getattr(kb, field) for field in changes}
            for field, value in changes.items():
                setattr(kb, field, value)
                flag_modified(kb, field)
            if actor_id is not None:
                kb.updated_by = actor_id
            entry = record_admin_change(
                session,
                "update_knowledge_base",
                kb.__tablename__,
                kb.id,
                actor_id,
                changes.keys(),
            )
            entry.knowledge_base_id = kb.id
            entry.before = _update_history(previous)
            entry.after = {**entry.after, **_update_history(changes)}
        session.commit()
        session.refresh(kb)
        return kb

    def lock_active_ids(self, session: Session, ids: list[int]) -> None:
        # A consistent lock order lets engine writers and deletion serialize on
        # the same KB rows even when an engine references several of them.
        if not ids:
            return
        rows = session.exec(
            select(KnowledgeBase.id)
            .where(KnowledgeBase.id.in_(ids), KnowledgeBase.deleted_at.is_(None))
            .order_by(KnowledgeBase.id)
            .with_for_update()
        ).all()
        missing = set(ids).difference(rows)
        if missing:
            raise KBNotFound(min(missing))

    def delete(
        self,
        session: Session,
        knowledge_base: KnowledgeBase,
        *,
        actor_id: UUID | None = None,
    ) -> None:
        self.lock_active_ids(session, [knowledge_base.id])
        linked = self.list_linked_chat_engines(
            session, knowledge_base.id, current_read=True
        )
        if linked:
            raise KBIsUsedByChatEngines(knowledge_base.id, len(linked))
        knowledge_base.deleted_at = datetime.now(UTC)
        knowledge_base.deleted_by = actor_id
        session.add(knowledge_base)
        entry = record_admin_change(
            session,
            "delete_knowledge_base",
            knowledge_base.__tablename__,
            knowledge_base.id,
            actor_id,
            ["deleted_at", "deleted_by"],
        )
        entry.knowledge_base_id = knowledge_base.id
        entry.before = {"active": True}
        entry.after = {"actor_id": entry.actor_id, "active": False}
        session.commit()

    def get_index_overview(self, session: Session, kb: KnowledgeBase) -> dict:
        # TODO: store and query the count numbers in the knowledge base table.
        documents_total = self.count_documents(session, kb)
        chunks_total = self.count_chunks(session, kb)
        overview_data = {
            "documents": {"total": documents_total},
            "chunks": {"total": chunks_total},
        }

        if IndexMethod.VECTOR in kb.index_methods:
            overview_data.update(
                self.count_documents_by_vector_index_status(session, kb)
            )

        if IndexMethod.KNOWLEDGE_GRAPH in kb.index_methods:
            relationships_total = self.count_relationships(session, kb)
            entities_total = self.count_entities(session, kb)
            overview_data.update(
                {
                    "entities": {"total": entities_total},
                    "relationships": {"total": relationships_total},
                }
            )
            overview_data.update(self.count_chunks_by_kg_index_status(session, kb))

        return overview_data

    def count_data_sources(self, session: Session, kb: KnowledgeBase) -> int:
        return session.scalar(
            select(func.count(KnowledgeBaseDataSource.data_source_id)).where(
                KnowledgeBaseDataSource.knowledge_base_id == kb.id
            )
        )

    def count_documents(self, session: Session, kb: KnowledgeBase) -> int:
        return session.scalar(
            select(func.count(Document.id)).where(Document.knowledge_base_id == kb.id)
        )

    def count_chunks(self, session: Session, kb: KnowledgeBase):
        chunk_repo = ChunkRepo(get_kb_chunk_model(kb))
        return chunk_repo.count(session)

    def count_relationships(self, session: Session, kb: KnowledgeBase):
        graph_repo = get_kb_graph_repo(kb)
        return graph_repo.count_relationships(session)

    def count_entities(self, session: Session, kb: KnowledgeBase):
        graph_repo = get_kb_graph_repo(kb)
        return graph_repo.count_entities(session)

    def count_documents_by_vector_index_status(
        self, session: Session, kb: KnowledgeBase
    ) -> dict:
        stmt = (
            select(Document.index_status, func.count(Document.id))
            .where(Document.knowledge_base_id == kb.id)
            .group_by(Document.index_status)
            .order_by(Document.index_status)
        )
        results = session.exec(stmt).all()
        vector_index_status = {s: c for s, c in results}

        return {
            "vector_index": vector_index_status,
        }

    def count_chunks_by_kg_index_status(
        self, session: Session, kb: KnowledgeBase
    ) -> dict:
        # FIXME: Maybe we should count the documents (instead of chunks) like vector index?
        chunk_model = get_kb_chunk_model(kb)
        stmt = (
            select(chunk_model.index_status, func.count(chunk_model.id))
            .where(chunk_model.document.has(Document.knowledge_base_id == kb.id))
            .group_by(chunk_model.index_status)
            .order_by(chunk_model.index_status)
        )
        results = session.exec(stmt).all()
        kg_index_status = {s: c for s, c in results}

        return {"kg_index": kg_index_status}

    def batch_update_document_status(
        self, session: Session, document_ids: list[int], status: DocIndexTaskStatus
    ):
        stmt = (
            update(Document)
            .where(Document.id.in_(document_ids))
            .values(index_status=status)
        )
        session.exec(stmt)
        session.commit()

    def set_failed_documents_status_to_pending(
        self, session: Session, kb: KnowledgeBase
    ) -> list[int]:
        stmt = select(Document.id).where(
            Document.knowledge_base_id == kb.id,
            Document.index_status == DocIndexTaskStatus.FAILED,
        )
        failed_document_ids = session.exec(stmt).all()
        self.batch_update_document_status(
            session, failed_document_ids, DocIndexTaskStatus.PENDING
        )
        return failed_document_ids

    def batch_update_chunk_status(
        self,
        session: Session,
        chunk_model: Type[SQLModel],
        chunk_ids: list[int],
        status: KgIndexStatus,
    ):
        stmt = (
            update(chunk_model)
            .where(chunk_model.id.in_(chunk_ids))
            .values(index_status=status)
        )
        session.exec(stmt)
        session.commit()

    def set_failed_chunks_status_to_pending(
        self, session: Session, kb: KnowledgeBase
    ) -> list[int]:
        chunk_model = get_kb_chunk_model(kb)
        stmt = select(chunk_model.id).where(
            chunk_model.document.has(
                (Document.knowledge_base_id == kb.id)
                & Document.index_status.not_in(
                    [DocIndexTaskStatus.PENDING, DocIndexTaskStatus.RUNNING]
                )
            ),
            chunk_model.index_status == KgIndexStatus.FAILED,
        )
        chunk_ids = session.exec(stmt).all()

        # Update status.
        self.batch_update_chunk_status(
            session, chunk_model, chunk_ids, KgIndexStatus.PENDING
        )

        return chunk_ids

    def list_vector_index_built_errors(
        self,
        session: Session,
        kb: KnowledgeBase,
        params: Params | None = Params(),
    ) -> Page[VectorIndexError]:
        query = (
            select(
                Document.id,
                Document.name,
                Document.source_uri,
                Document.index_result,
            )
            .where(
                Document.knowledge_base_id == kb.id,
                Document.index_status == DocIndexTaskStatus.FAILED,
            )
            .order_by(Document.id.desc())
        )

        return paginate(
            session,
            query,
            params,
            transformer=lambda rows: [
                VectorIndexError(
                    document_id=row[0],
                    document_name=row[1],
                    source_uri=row[2],
                    error=row[3],
                )
                for row in rows
            ],
        )

    def list_kg_index_built_errors(
        self,
        session: Session,
        kb: KnowledgeBase,
        params: Params | None = Params(),
    ) -> Page[KGIndexError]:
        chunk_model = get_kb_chunk_model(kb)
        query = (
            select(
                Document.id,
                Document.name,
                chunk_model.source_uri,
                chunk_model.id,
                chunk_model.index_result,
            )
            .join(Document)
            .where(
                chunk_model.document_id == Document.id,
                Document.knowledge_base_id == kb.id,
                chunk_model.index_status == KgIndexStatus.FAILED,
            )
            .order_by(chunk_model.id.desc())
        )

        return paginate(
            session,
            query,
            params,
            transformer=lambda rows: [
                KGIndexError(
                    document_id=row[0],
                    document_name=row[1],
                    source_uri=row[2],
                    chunk_id=row[3],
                    error=row[4],
                )
                for row in rows
            ],
        )

    def get_kb_datasource(
        self,
        session: Session,
        kb: KnowledgeBase,
        datasource_id: int,
        show_soft_deleted: bool = False,
    ) -> DataSource:
        stmt = (
            select(DataSource)
            .join(KnowledgeBaseDataSource)
            .where(
                DataSource.id == datasource_id,
                KnowledgeBaseDataSource.knowledge_base_id == kb.id,
            )
        )
        if not show_soft_deleted:
            stmt = stmt.where(DataSource.deleted_at == None)
        return session.exec(stmt).first()

    def must_get_kb_datasource(
        self,
        session: Session,
        kb: KnowledgeBase,
        datasource_id: int,
        show_soft_deleted: bool = False,
    ) -> DataSource:
        data_source = self.get_kb_datasource(
            session, kb, datasource_id, show_soft_deleted
        )
        if data_source is None:
            raise KBDataSourceNotFound(kb.id, datasource_id)
        return data_source

    def add_kb_datasource(
        self,
        session: Session,
        kb: KnowledgeBase,
        data_source: DataSource,
        *,
        actor_id: UUID,
    ) -> DataSource:
        try:
            self.lock_active_ids(session, [kb.id])
            if data_source.id is not None and self.lock_datasource(
                session, data_source.id
            ):
                # Reattaching a source cancels unprocessed retirement of this pair.
                removal = session.get(
                    PendingDataSourceRemoval,
                    (kb.id, data_source.id),
                    with_for_update=True,
                )
                if removal is not None:
                    session.delete(removal)
            session.add(data_source)
            kb.data_sources.append(data_source)
            session.add(kb)
            session.flush()
            entry = record_admin_change(
                session,
                "attach_knowledge_base_source",
                kb.__tablename__,
                kb.id,
                actor_id,
                {"data_source_id"},
            )
            entry.knowledge_base_id = kb.id
            entry.after = {"actor_id": entry.actor_id, "data_source_id": data_source.id}
            session.commit()
        except Exception:
            session.rollback()
            raise
        session.refresh(data_source)

        return data_source

    def list_kb_datasources(
        self, session: Session, kb_id: int, params: Params | None = Params()
    ) -> Page[DataSource]:
        query = (
            select(DataSource)
            .join(KnowledgeBaseDataSource)
            .where(
                DataSource.deleted_at == None,
                KnowledgeBaseDataSource.knowledge_base_id == kb_id,
            )
            .order_by(DataSource.created_at.desc())
        )
        return paginate(session, query, params)

    def lock_datasource(self, session: Session, datasource_id: int) -> bool:
        return (
            session.exec(
                select(DataSource.id)
                .where(DataSource.id == datasource_id)
                .with_for_update()
            ).first()
            is not None
        )

    def remove_kb_datasource(
        self, session: Session, kb_id: int, datasource_id: int
    ) -> None:
        self.lock_active_ids(session, [kb_id])
        if not self.lock_datasource(session, datasource_id):
            raise KBDataSourceNotFound(kb_id, datasource_id)
        # A retry after a broker failure can schedule the same committed removal.
        if session.get(
            PendingDataSourceRemoval, (kb_id, datasource_id), with_for_update=True
        ):
            return
        link = session.get(
            KnowledgeBaseDataSource, (kb_id, datasource_id), with_for_update=True
        )
        if link is None:
            raise KBDataSourceNotFound(kb_id, datasource_id)
        session.delete(link)
        session.add(
            PendingDataSourceRemoval(
                knowledge_base_id=kb_id, data_source_id=datasource_id
            )
        )

    def delete_unused_datasources(self, session: Session, ids: list[int]) -> None:
        if not ids:
            return
        from app.file_storage.retirement import queue_source_uploads

        eligible = [DataSource.id.in_(ids)]
        for model in (KnowledgeBaseDataSource, PendingDataSourceRemoval, Document):
            referenced = select(model.data_source_id).where(
                model.data_source_id == DataSource.id
            )
            eligible.append(~referenced.exists())
        sources = session.exec(
            select(DataSource.user_id, DataSource.config)
            .where(*eligible, DataSource.data_source_type == "file")
            .with_for_update()
        ).all()
        queue_source_uploads(session, sources)
        session.exec(
            delete(DataSource)
            .where(*eligible)
            .execution_options(synchronize_session=False)
        )

    def list_linked_chat_engines(
        self, session: Session, kb_id: int, *, current_read: bool = False
    ) -> list[ChatEngineDescriptor]:
        stmt = select(
            ChatEngine.id,
            ChatEngine.name,
            ChatEngine.is_default,
            ChatEngine.engine_options["knowledge_base"],
        ).where(ChatEngine.deleted_at.is_(None))
        if current_read:
            # Read committed link changes after obtaining the KB row lock.
            stmt = stmt.with_for_update()
        return [
            ChatEngineDescriptor(id=engine_id, name=name, is_default=is_default)
            for engine_id, name, is_default, config in session.exec(stmt)
            if config is not None
            and kb_id in KnowledgeBaseOption.model_validate(config).ids()
        ]


knowledge_base_repo = KnowledgeBaseRepo()
