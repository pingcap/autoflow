from celery.utils.log import get_task_logger
from sqlalchemy import delete
from sqlmodel import Session, select

from app.celery import app as celery_app
from app.core.db import engine
from app.exceptions import KBDataSourceNotFound, KBNotFound
from app.models import (
    Document,
    KnowledgeBaseDataSource,
    DataSource,
)
from app.models.knowledge_base import PendingDataSourceRemoval
from app.rag.datasource import get_data_source_loader
from app.repositories import knowledge_base_repo, document_repo
from .build_index import build_index_for_document
from ..models.chunk import get_kb_chunk_model
from ..models.entity import get_kb_entity_model
from ..models.relationship import get_kb_relationship_model
from ..rag.knowledge_base.index_store import (
    get_kb_tidb_vector_store,
    get_kb_tidb_graph_store,
)
from ..repositories.chunk import ChunkRepo
from ..repositories.graph import GraphRepo

logger = get_task_logger(__name__)


@celery_app.task
def import_documents_for_knowledge_base(kb_id: int):
    try:
        with Session(engine) as session:
            kb = knowledge_base_repo.must_get(session, kb_id)
            data_sources = kb.data_sources
            for data_source in data_sources:
                import_documents_from_kb_datasource(kb.id, data_source.id)

        logger.info(f"Successfully imported documents for knowledge base #{kb_id}")
    except KBNotFound:
        logger.error(f"Knowledge base #{kb_id} is not found")
    except Exception as e:
        logger.exception(
            f"Failed to import documents for knowledge base #{kb_id}", exc_info=e
        )


@celery_app.task
def import_documents_from_kb_datasource(kb_id: int, data_source_id: int):
    try:
        with Session(engine) as session:
            kb = knowledge_base_repo.must_get(session, kb_id)
            data_source = knowledge_base_repo.must_get_kb_datasource(
                session, kb, data_source_id
            )

            logger.info(
                f"Loading documents from data source #{data_source_id} for knowledge base #{kb_id}"
            )
            loader = get_data_source_loader(
                session,
                kb_id,
                data_source.data_source_type,
                data_source.id,
                data_source.user_id,
                data_source.config,
            )

            for document in loader.load_documents():
                # Loading may span several commits. Serialize each write with removal.
                knowledge_base_repo.lock_active_ids(session, [kb_id])
                membership = session.get(
                    KnowledgeBaseDataSource,
                    (kb_id, data_source_id),
                    with_for_update=True,
                )
                if membership is None:
                    return
                if (document.knowledge_base_id, document.data_source_id) != (
                    kb_id,
                    data_source_id,
                ):
                    raise ValueError(
                        "Document scope differs from its source membership"
                    )
                session.add(document)
                session.commit()

                build_index_for_document.delay(kb_id, document.id)

        stats_for_knowledge_base.delay(kb_id)
        logger.info(
            f"Successfully imported documents for from datasource #{data_source_id}"
        )
    except (KBNotFound, KBDataSourceNotFound):
        logger.info(
            "Skipping import for inactive KB/source pair (%s, %s)",
            kb_id,
            data_source_id,
        )
    except Exception as e:
        logger.exception(
            f"Failed to import documents from data source #{data_source_id} of knowledge base #{kb_id}",
            exc_info=e,
        )


@celery_app.task
def stats_for_knowledge_base(kb_id: int):
    try:
        with Session(engine) as session:
            kb = knowledge_base_repo.must_get(session, kb_id)

            documents_total = knowledge_base_repo.count_documents(session, kb)
            data_sources_total = knowledge_base_repo.count_data_sources(session, kb)

            kb.documents_total = documents_total
            kb.data_sources_total = data_sources_total

            session.add(kb)
            session.commit()

        logger.info(f"Successfully running stats for knowledge base #{kb_id}")
    except KBNotFound:
        logger.error(f"Knowledge base #{kb_id} is not found")
    except Exception as e:
        logger.exception(f"Failed to run stats for knowledge base #{kb_id}", exc_info=e)


@celery_app.task
def purge_knowledge_base_related_resources(kb_id: int):
    """
    Purge all resources related to a knowledge base.

    Related resources:
        - documents
        - chunks
        - indexes
            - vector index
            - knowledge graph index
        - data sources
    """

    with Session(engine) as session:
        try:
            knowledge_base = knowledge_base_repo.must_get(
                session, kb_id, show_soft_deleted=True
            )
        except KBNotFound:
            return
        if (
            knowledge_base.deleted_at is None
            or knowledge_base_repo.list_linked_chat_engines(session, kb_id)
        ):
            logger.warning(
                "Skipping purge of active or referenced knowledge base #%s", kb_id
            )
            return

        # Drop entities_{kb_id}, relationships_{kb_id} tables.
        tidb_graph_store = get_kb_tidb_graph_store(session, knowledge_base)
        tidb_graph_store.drop_table_schema()
        logger.info(
            f"Dropped tidb graph store of knowledge base #{kb_id} successfully."
        )

        # Drop chunks_{kb_id} table.
        tidb_vector_store = get_kb_tidb_vector_store(session, knowledge_base)
        tidb_vector_store.drop_table_schema()

        logger.info(
            f"Dropped tidb vector store of knowledge base #{kb_id} successfully."
        )

        # DDL above can commit implicitly on TiDB. Collect all owned memberships
        # afterwards, including removals that were queued before the KB retired.
        sources = set()
        for model in (KnowledgeBaseDataSource, PendingDataSourceRemoval):
            sources.update(
                session.exec(
                    select(model.data_source_id)
                    .where(model.knowledge_base_id == kb_id)
                    .with_for_update()
                )
            )
        # Earlier workers removed the membership before enqueuing cleanup.
        legacy_sources = (
            select(Document.data_source_id)
            .join(DataSource, DataSource.id == Document.data_source_id)
            .where(
                Document.knowledge_base_id == kb_id, DataSource.deleted_at.is_not(None)
            )
        )
        sources.update(session.exec(legacy_sources))
        for source_id in sorted(sources):
            knowledge_base_repo.lock_datasource(session, source_id)
        session.exec(delete(Document).where(Document.knowledge_base_id == kb_id))
        for model in (KnowledgeBaseDataSource, PendingDataSourceRemoval):
            session.exec(delete(model).where(model.knowledge_base_id == kb_id))
        knowledge_base_repo.delete_unused_datasources(session, sorted(sources))
        session.delete(knowledge_base)
        logger.info(f"Deleted knowledge base #{kb_id} successfully.")

        session.commit()


@celery_app.task
def purge_kb_datasource_related_resources(kb_id: int, datasource_id: int):
    """
    Purge all resources related to the deleted datasource in the knowledge base.
    """

    with Session(engine) as session:
        try:
            knowledge_base_repo.lock_active_ids(session, [kb_id])
        except KBNotFound:
            return  # Whole-KB retirement also owns its pending removals.
        if not knowledge_base_repo.lock_datasource(session, datasource_id):
            return
        pair = (kb_id, datasource_id)
        if session.get(KnowledgeBaseDataSource, pair, with_for_update=True) is not None:
            return
        removal = session.get(PendingDataSourceRemoval, pair, with_for_update=True)
        if removal is None:
            # Old releases detached the link and soft-deleted the source. Only
            # proceed when persisted documents establish the exact retired pair.
            legacy_document = session.exec(
                select(Document.id)
                .join(DataSource, DataSource.id == Document.data_source_id)
                .where(
                    Document.knowledge_base_id == kb_id,
                    DataSource.id == datasource_id,
                    DataSource.deleted_at.is_not(None),
                )
                .limit(1)
                .with_for_update()
            ).first()
            if legacy_document is None:
                return

        kb = knowledge_base_repo.must_get(session, kb_id)
        chunk_model = get_kb_chunk_model(kb)
        entity_model = get_kb_entity_model(kb)
        relationship_model = get_kb_relationship_model(kb)

        chunk_repo = ChunkRepo(chunk_model)
        graph_repo = GraphRepo(entity_model, relationship_model, chunk_model)

        graph_repo.delete_data_source_relationships(session, kb_id, datasource_id)
        logger.info(
            f"Deleted relationships generated by chunks from data source #{datasource_id} successfully."
        )

        graph_repo.delete_orphaned_entities(session)
        logger.info("Deleted orphaned entities successfully.")

        chunk_repo.delete_by_datasource(session, kb_id, datasource_id)
        logger.info(f"Deleted chunks from data source #{datasource_id} successfully.")

        document_repo.delete_by_datasource(session, kb_id, datasource_id)
        logger.info(
            f"Deleted documents from data source #{datasource_id} successfully."
        )

        if removal is not None:
            session.delete(removal)
            session.flush()
        knowledge_base_repo.delete_unused_datasources(session, [datasource_id])

        session.commit()

    stats_for_knowledge_base.delay(kb_id)
