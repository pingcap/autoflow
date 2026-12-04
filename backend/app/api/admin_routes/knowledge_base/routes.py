import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi_pagination import Params, Page
from app.rag.datasource.file import FileUploadUnavailable
from app.api.deps import SessionDep, CurrentSuperuserDep, KnowledgeBaseOperatorDep
from app.models.data_source import DataSourceType
from app.models.knowledge_base import GeneralChunkingConfig, IndexMethod
from app.rag.knowledge_base.index_store import (
    init_kb_tidb_vector_store,
    init_kb_tidb_graph_store,
)
from .models import (
    KnowledgeBaseDetail,
    KnowledgeBaseItem,
    KnowledgeBaseCreate,
    KnowledgeBaseUpdate,
    VectorIndexError,
    KGIndexError,
)
from app.exceptions import (
    InternalServerError,
)
from app.models import (
    DataSource,
    KnowledgeBase,
)
from app.repositories import (
    embedding_model_repo,
    llm_repo,
    knowledge_base_repo,
)
from app.tasks import (
    build_kg_index_for_chunk,
    build_index_for_document,
)
from app.tasks.knowledge_base import (
    import_documents_for_knowledge_base,
    stats_for_knowledge_base,
    purge_knowledge_base_related_resources,
)
from ..models import ChatEngineDescriptor

router = APIRouter()
operator_router = APIRouter()
logger = logging.getLogger(__name__)


@operator_router.post("/admin/knowledge_bases")
def create_knowledge_base(
    session: SessionDep, user: KnowledgeBaseOperatorDep, create: KnowledgeBaseCreate
) -> KnowledgeBaseDetail | KnowledgeBaseItem:
    if not user.is_superuser and (
        create.llm_id is not None
        or create.embedding_model_id is not None
        or create.index_methods != [IndexMethod.VECTOR]
        or create.chunking_config != GeneralChunkingConfig()
        or any(
            source.data_source_type != DataSourceType.FILE
            for source in create.data_sources
        )
    ):
        raise HTTPException(
            status_code=403, detail="File imports require the default indexing settings"
        )
    try:
        for source in create.data_sources:
            source.check_uploads(session, user.id)
        # The relationship persists sources in the knowledge base transaction
        # while all of its referenced uploads are still locked.
        data_sources = [
            DataSource(
                name=source.name,
                description="",
                user_id=user.id,
                data_source_type=source.data_source_type,
                config=source.config,
            )
            for source in create.data_sources
        ]

        if not create.llm_id:
            create.llm_id = llm_repo.must_get_default(session).id

        if not create.embedding_model_id:
            create.embedding_model_id = embedding_model_repo.must_get_default(
                session
            ).id

        knowledge_base = KnowledgeBase(
            name=create.name,
            description=create.description,
            index_methods=create.index_methods,
            llm_id=create.llm_id,
            embedding_model_id=create.embedding_model_id,
            chunking_config=create.chunking_config.model_dump(),
            data_sources=data_sources,
            created_by=user.id,
            updated_by=user.id,
        )
        knowledge_base = knowledge_base_repo.create(session, knowledge_base)

        # The repository has already committed this ID and its audit record.
        knowledge_base_id = knowledge_base.id
        try:
            init_kb_tidb_vector_store(session, knowledge_base)
            init_kb_tidb_graph_store(session, knowledge_base)
            import_documents_for_knowledge_base.delay(knowledge_base_id)
        except Exception as exc:
            logger.exception("Setup failed for knowledge base %s", knowledge_base_id)
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Knowledge base #{knowledge_base_id} was created. "
                    "Ask an administrator to check its index setup and import status "
                    "before submitting more files."
                ),
            ) from exc

        if not user.is_superuser:
            return KnowledgeBaseItem.model_validate(
                knowledge_base, from_attributes=True
            )
        return knowledge_base
    except FileUploadUnavailable as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()


@operator_router.get("/admin/knowledge_bases")
def list_knowledge_bases(
    session: SessionDep,
    user: KnowledgeBaseOperatorDep,
    params: Params = Depends(),
) -> Page[KnowledgeBaseItem]:
    return knowledge_base_repo.paginate(
        session, params, created_by=None if user.is_superuser else user.id
    )


@operator_router.get("/admin/knowledge_bases/{knowledge_base_id}")
def get_knowledge_base(
    session: SessionDep,
    user: KnowledgeBaseOperatorDep,
    knowledge_base_id: int,
) -> KnowledgeBaseDetail | KnowledgeBaseItem:
    try:
        kb = knowledge_base_repo.must_get(
            session,
            knowledge_base_id,
            created_by=None if user.is_superuser else user.id,
        )
        if not user.is_superuser:
            return KnowledgeBaseItem.model_validate(kb, from_attributes=True)
        return kb
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()


@router.put("/admin/knowledge_bases/{knowledge_base_id}")
def update_knowledge_base_setting(
    session: SessionDep,
    user: CurrentSuperuserDep,
    knowledge_base_id: int,
    update: KnowledgeBaseUpdate,
) -> KnowledgeBaseDetail:
    try:
        knowledge_base = knowledge_base_repo.must_get(session, knowledge_base_id)
        knowledge_base = knowledge_base_repo.update(
            session, knowledge_base, update, actor_id=user.id
        )
        return knowledge_base
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()


@router.get("/admin/knowledge_bases/{kb_id}/linked_chat_engines")
def list_kb_linked_chat_engines(
    session: SessionDep, user: CurrentSuperuserDep, kb_id: int
) -> list[ChatEngineDescriptor]:
    try:
        kb = knowledge_base_repo.must_get(session, kb_id)
        return knowledge_base_repo.list_linked_chat_engines(session, kb.id)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()


@router.delete("/admin/knowledge_bases/{kb_id}")
def delete_knowledge_base(session: SessionDep, user: CurrentSuperuserDep, kb_id: int):
    try:
        kb = knowledge_base_repo.must_get(session, kb_id)

        knowledge_base_repo.delete(session, kb, actor_id=user.id)

        # Trigger purge knowledge base related resources after 5 seconds.
        purge_knowledge_base_related_resources.apply_async(args=[kb_id], countdown=5)

        return {"detail": f"Knowledge base #{kb_id} is deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()


@router.get("/admin/knowledge_bases/{knowledge_base_id}/overview")
def get_knowledge_base_index_overview(
    session: SessionDep,
    user: CurrentSuperuserDep,
    knowledge_base_id: int,
) -> dict:
    try:
        knowledge_base = knowledge_base_repo.must_get(session, knowledge_base_id)

        stats_for_knowledge_base.delay(knowledge_base.id)

        return knowledge_base_repo.get_index_overview(session, knowledge_base)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()


@router.get("/admin/knowledge_bases/{kb_id}/vector-index-errors")
def list_kb_vector_index_errors(
    session: SessionDep,
    user: CurrentSuperuserDep,
    kb_id: int,
    params: Params = Depends(),
) -> Page[VectorIndexError]:
    try:
        kb = knowledge_base_repo.must_get(session, kb_id)
        return knowledge_base_repo.list_vector_index_built_errors(session, kb, params)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()


@router.get("/admin/knowledge_bases/{kb_id}/kg-index-errors")
def list_kb_kg_index_errors(
    session: SessionDep,
    user: CurrentSuperuserDep,
    kb_id: int,
    params: Params = Depends(),
) -> Page[KGIndexError]:
    try:
        kb = knowledge_base_repo.must_get(session, kb_id)
        return knowledge_base_repo.list_kg_index_built_errors(session, kb, params)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()


@router.post("/admin/knowledge_bases/{kb_id}/retry-failed-index-tasks")
def retry_failed_tasks(
    session: SessionDep,
    user: CurrentSuperuserDep,
    kb_id: int,
) -> dict:
    try:
        kb = knowledge_base_repo.must_get(session, kb_id)

        # Retry failed vector index tasks.
        document_ids = knowledge_base_repo.set_failed_documents_status_to_pending(
            session, kb
        )
        for document_id in document_ids:
            build_index_for_document.delay(kb_id, document_id)
        logger.info(f"Triggered {len(document_ids)} documents to rebuilt vector index.")

        # Retry failed kg index tasks.
        chunk_ids = knowledge_base_repo.set_failed_chunks_status_to_pending(session, kb)
        for chunk_id in chunk_ids:
            build_kg_index_for_chunk.delay(kb_id, chunk_id)
        logger.info(
            f"Triggered {len(chunk_ids)} chunks to rebuilt knowledge graph index."
        )

        return {
            "detail": f"Triggered reindex {len(document_ids)} documents and {len(chunk_ids)} chunks of knowledge base #{kb_id}.",
            "reindex_document_ids": document_ids,
            "reindex_chunk_ids": chunk_ids,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(e)
        raise InternalServerError()
