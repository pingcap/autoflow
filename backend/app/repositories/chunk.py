from typing import Type
from uuid import UUID

from sqlalchemy import func, delete, select as sa_select
from sqlmodel import Session, select, SQLModel
from app.repositories.base_repo import BaseRepo

from app.models import (
    Document as DBDocument,
)


class ChunkRepo(BaseRepo):
    def __init__(self, chunk_model: Type[SQLModel]):
        self.model_cls = chunk_model

    def document_exists_chunks(self, session: Session, document_id: int) -> bool:
        return (
            session.exec(
                select(self.model_cls).where(self.model_cls.document_id == document_id)
            ).first()
            is not None
        )

    def get_documents_by_chunk_ids(
        self, session: Session, chunk_ids: list[str]
    ) -> list[DBDocument]:
        stmt = select(DBDocument).where(
            DBDocument.id.in_(
                select(self.model_cls.document_id).where(
                    self.model_cls.id.in_(chunk_ids),
                )
            ),
        )
        return list(session.exec(stmt).all())

    def get_document_chunks(
        self,
        session: Session,
        document_id: int,
        *,
        limit: int,
        after: UUID | None = None,
        chunk_id: UUID | None = None,
        include_embedding: bool = False,
    ):
        chunk = self.model_cls
        columns = [
            chunk.id,
            chunk.document_id,
            chunk.hash,
            chunk.text,
            chunk.meta,
            chunk.relations,
            chunk.source_uri,
            chunk.index_status,
            chunk.index_result,
            chunk.created_at,
            chunk.updated_at,
        ]
        if include_embedding:
            columns.append(chunk.embedding)
        stmt = sa_select(*columns).where(chunk.document_id == document_id)
        if after is not None:
            stmt = stmt.where(chunk.id > after)
        if chunk_id is not None:
            stmt = stmt.where(chunk.id == chunk_id)
        return session.execute(stmt.order_by(chunk.id).limit(limit)).mappings().all()

    def fetch_by_document_ids(self, session: Session, document_ids: list[int]):
        return session.exec(
            select(self.model_cls).where(self.model_cls.document_id.in_(document_ids))
        ).all()

    def count(self, session: Session):
        return session.scalar(select(func.count(self.model_cls.id)))

    def delete_by_datasource(self, session: Session, kb_id: int, datasource_id: int):
        doc_ids_subquery = select(DBDocument.id).where(
            DBDocument.knowledge_base_id == kb_id,
            DBDocument.data_source_id == datasource_id,
        )
        stmt = delete(self.model_cls).where(
            self.model_cls.document_id.in_(doc_ids_subquery)
        )
        session.exec(stmt)

    def delete_by_document(self, session: Session, document_id: int):
        stmt = delete(self.model_cls).where(self.model_cls.document_id == document_id)
        session.exec(stmt)
