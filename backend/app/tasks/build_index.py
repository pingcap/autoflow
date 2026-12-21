from uuid import UUID, uuid4
from sqlalchemy.orm import lazyload
from sqlmodel import Session, select, update
from celery.utils.log import get_task_logger

from app.celery import app as celery_app
from app.core.db import engine
from app.models import (
    Document as DBDocument,
    DocIndexTaskStatus,
    KgIndexStatus,
)
from app.models.chunk import get_kb_chunk_model
from app.models.index_result import IndexFailure, index_failure
from app.models.knowledge_base import IndexMethod
from app.rag.build_index import IndexService
from app.rag.knowledge_base.config import get_kb_llm, get_kb_embed_model
from app.repositories import knowledge_base_repo

logger = get_task_logger(__name__)


# TODO: refactor: divide into two tasks: build_vector_index_for_document and build_kg_index_for_document


@celery_app.task(bind=True)
def build_index_for_document(self, knowledge_base_id: int, document_id: int):
    # Pre-check before building index.
    with Session(engine, expire_on_commit=False) as session:
        kb = knowledge_base_repo.must_get(session, knowledge_base_id)

        # Check document.
        db_document = session.get(
            DBDocument, document_id, options=[lazyload("*")], with_for_update=True
        )
        if db_document is None or db_document.knowledge_base_id != kb.id:
            logger.error(
                "Document #%s is not in knowledge base #%s", document_id, kb.id
            )
            return

        if db_document.index_status not in (
            DocIndexTaskStatus.PENDING,
            DocIndexTaskStatus.NOT_STARTED,
        ):
            logger.info(f"Document #{document_id} is not in pending state")
            return

        if not db_document.content.strip():
            db_document.index_status = DocIndexTaskStatus.FAILED
            db_document.index_result = IndexFailure.EMPTY_DOCUMENT.value
            session.commit()
            return

        # Init knowledge base index service。
        try:
            llm = get_kb_llm(session, kb)
            embed_model = get_kb_embed_model(session, kb)
            index_service = IndexService(llm, embed_model, kb)
        except ValueError:
            # LLM may not be available yet(eg. bootstrapping), retry after specified time
            logger.warning(
                "Index configuration unavailable for document #%s. Retrying in one minute.",
                document_id,
            )
            index_service = None
        except Exception as exc:
            result = index_failure(exc).value
            logger.error(
                "Index configuration failed for document #%s: %s", document_id, result
            )
            session.rollback()
            session.exec(
                update(DBDocument)
                .where(
                    DBDocument.id == document_id,
                    DBDocument.knowledge_base_id == knowledge_base_id,
                    DBDocument.index_status.in_(
                        [DocIndexTaskStatus.PENDING, DocIndexTaskStatus.NOT_STARTED]
                    ),
                )
                .values(index_status=DocIndexTaskStatus.FAILED, index_result=result)
            )
            session.commit()
            return

        if index_service is None:
            # Retry outside the provider's exception context.
            raise self.retry(countdown=60)

        # The running result identifies this attempt even across a forced retry.
        attempt = f"Indexing document ({uuid4()})"
        db_document.index_result = attempt
        db_document.index_status = DocIndexTaskStatus.RUNNING
        session.add(db_document)
        session.commit()

    # Build vector index.
    try:
        with Session(engine) as index_session:
            if not index_service.build_vector_index_for_document(
                index_session, db_document, attempt
            ):
                return
        logger.info(f"Built vector index for document #{document_id} successfully.")
    except Exception as exc:
        error_msg = index_failure(exc).value
        logger.error(
            "Vector indexing failed for document #%s: %s", document_id, error_msg
        )
        with Session(engine) as session:
            session.exec(
                update(DBDocument)
                .where(
                    DBDocument.id == document_id,
                    DBDocument.knowledge_base_id == knowledge_base_id,
                    DBDocument.index_status == DocIndexTaskStatus.RUNNING,
                    DBDocument.index_result == attempt,
                )
                .values(index_status=DocIndexTaskStatus.FAILED, index_result=error_msg)
            )
            session.commit()
        return

    # Build knowledge graph index.
    with Session(engine, expire_on_commit=False) as session:
        kb = knowledge_base_repo.must_get(session, knowledge_base_id)
        if IndexMethod.KNOWLEDGE_GRAPH not in kb.index_methods:
            return

        chunk = get_kb_chunk_model(kb)
        chunk_ids = session.exec(
            select(chunk.id).where(chunk.document_id == document_id)
        ).all()
        for chunk_id in chunk_ids:
            build_kg_index_for_chunk.delay(knowledge_base_id, chunk_id)


@celery_app.task
def build_kg_index_for_chunk(knowledge_base_id: int, chunk_id: UUID):
    with Session(engine, expire_on_commit=False) as session:
        kb = knowledge_base_repo.must_get(session, knowledge_base_id)

        # Check chunk.
        chunk_model = get_kb_chunk_model(kb)
        db_chunk = session.get(
            chunk_model, chunk_id, options=[lazyload("*")], with_for_update=True
        )
        if db_chunk is None:
            logger.error(f"Chunk #{chunk_id} is not found")
            return

        if db_chunk.index_status not in (
            KgIndexStatus.PENDING,
            KgIndexStatus.NOT_STARTED,
        ):
            logger.info(f"Chunk #{chunk_id} is not in pending state")
            return

        db_chunk.index_status = KgIndexStatus.RUNNING
        session.add(db_chunk)
        session.commit()

    try:
        with Session(engine) as index_session:
            llm = get_kb_llm(index_session, kb)
            embed_model = get_kb_embed_model(index_session, kb)
            index_service = IndexService(llm, embed_model, kb)
            index_service.build_kg_index_for_chunk(index_session, db_chunk)

        with Session(engine) as session:
            session.exec(
                update(chunk_model)
                .where(
                    chunk_model.id == chunk_id,
                    chunk_model.index_status == KgIndexStatus.RUNNING,
                )
                .values(index_status=KgIndexStatus.COMPLETED, index_result=None)
            )
            session.commit()
            logger.info(
                f"Built knowledge graph index for chunk #{chunk_id} successfully."
            )
    except Exception as exc:
        error_msg = index_failure(exc).value
        logger.error("Graph indexing failed for chunk #%s: %s", chunk_id, error_msg)
        with Session(engine) as session:
            session.exec(
                update(chunk_model)
                .where(
                    chunk_model.id == chunk_id,
                    chunk_model.index_status == KgIndexStatus.RUNNING,
                )
                .values(index_status=KgIndexStatus.FAILED, index_result=error_msg)
            )
            session.commit()
