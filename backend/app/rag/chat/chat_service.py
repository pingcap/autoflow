from app.auth.chat_access import user_can_view_chat, user_can_edit_chat  # noqa: F401
from http import HTTPStatus
import logging
from collections.abc import Callable

from typing import Generator, List, Optional
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel
from sqlalchemy import text, delete
from sqlmodel import Session, select, func

from app.auth.chat_engines import can_use_private_engines
from app.api.routes.models import (
    RequiredConfigStatus,
    OptionalConfigStatus,
    NeedMigrationStatus,
)
from app.models import (
    ChatMessage as DBChatMessage,
    KnowledgeBase as DBKnowledgeBase,
    RerankerModel as DBRerankerModel,
    ChatEngine,
    User,
)
from app.models.recommend_question import RecommendQuestion
from app.rag.chat.retrieve.retrieve_flow import SourceDocument
from app.rag.chat.stream_protocol import ChatEvent
from app.rag.retrievers.knowledge_graph.schema import (
    KnowledgeGraphRetrievalResult,
    StoredKnowledgeGraph,
    RetrievedSubGraph,
)
from app.rag.knowledge_base.index_store import get_kb_tidb_graph_store
from app.repositories import knowledge_base_repo

from app.rag.chat.config import (
    ChatEngineConfig,
)
from app.rag.types import (
    ChatEventType,
    ChatMessageSate,
)
from app.repositories import chat_engine_repo
from app.repositories.embedding_model import embedding_model_repo
from app.repositories.llm import llm_repo
from app.security.prompt_template import SafePromptTemplate

logger = logging.getLogger(__name__)


class ChatResult(BaseModel):
    chat_id: UUID
    message_id: int
    content: str
    trace: Optional[str] = None
    sources: Optional[List[SourceDocument]] = []


def get_final_chat_result(
    generator: Generator[ChatEvent | str, None, None],
) -> ChatResult:
    trace, sources, content = None, [], ""
    chat_id, message_id = None, None
    for m in generator:
        if not isinstance(m, ChatEvent):
            continue
        if m.event_type == ChatEventType.MESSAGE_ANNOTATIONS_PART:
            if m.payload.state == ChatMessageSate.SOURCE_NODES:
                sources = m.payload.context
        elif m.event_type == ChatEventType.TEXT_PART:
            content += m.payload
        elif m.event_type == ChatEventType.DATA_PART:
            chat_id = m.payload.chat.id
            message_id = m.payload.assistant_message.id
            trace = m.payload.assistant_message.trace_url
        elif m.event_type == ChatEventType.ERROR_PART:
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                detail=m.payload,
            )
        else:
            pass
    return ChatResult(
        chat_id=chat_id,
        message_id=message_id,
        trace=trace,
        sources=sources,
        content=content,
    )


def get_graph_data_from_chat_message(
    db_session: Session,
    chat_message: DBChatMessage,
    engine_config: ChatEngineConfig,
) -> Optional[KnowledgeGraphRetrievalResult]:
    if not chat_message.graph_data:
        return None

    graph_data = chat_message.graph_data

    # For forward compatibility.
    if "version" not in graph_data:
        kb = engine_config.get_knowledge_bases(db_session)[0]
        graph_store = get_kb_tidb_graph_store(db_session, kb)
        return graph_store.get_subgraph_by_relationship_ids(graph_data["relationships"])

    # Stored Knowledge Graph -> Retrieved Knowledge Graph
    stored_kg = StoredKnowledgeGraph.model_validate(graph_data)
    if stored_kg.knowledge_base_id is not None:
        kb = knowledge_base_repo.must_get(db_session, stored_kg.knowledge_base_id)
        graph_store = get_kb_tidb_graph_store(db_session, kb)
        retrieved_kg = graph_store.get_subgraph_by_relationship_ids(
            ids=stored_kg.relationships, query=stored_kg.query
        )
        return retrieved_kg
    elif stored_kg.knowledge_base_ids is not None:
        kg_store_map = {}
        knowledge_base_set = set()
        relationship_set = set()
        entity_set = set()
        subgraphs = []

        for kb_id in stored_kg.knowledge_base_ids:
            kb = knowledge_base_repo.must_get(db_session, kb_id)
            knowledge_base_set.add(kb.to_descriptor())
            kg_store = get_kb_tidb_graph_store(db_session, kb)
            kg_store_map[kb_id] = kg_store

        for stored_subgraph in stored_kg.subgraphs:
            kg_store = kg_store_map.get(stored_subgraph.knowledge_base_id)
            if kg_store is None:
                continue
            relationship_ids = stored_subgraph.relationships
            subgraph = kg_store.get_subgraph_by_relationship_ids(
                ids=relationship_ids,
                query=stored_kg.query,
            )
            relationship_set.update(subgraph.relationships)
            entity_set.update(subgraph.entities)
            subgraphs.append(
                RetrievedSubGraph(
                    **subgraph.model_dump(),
                )
            )

        return KnowledgeGraphRetrievalResult(
            query=stored_kg.query,
            knowledge_bases=list(knowledge_base_set),
            relationships=list(relationship_set),
            entities=list(entity_set),
            subgraphs=subgraphs,
        )
    else:
        return None


def get_chat_message_subgraph(
    db_session: Session, chat_message: DBChatMessage, user: User | None = None
) -> KnowledgeGraphRetrievalResult:
    if not chat_message.graph_data:
        raise HTTPException(status_code=404, detail="Stored graph is unavailable")
    chat_engine: ChatEngine = chat_message.chat.engine
    engine_config = ChatEngineConfig.from_engine(
        chat_engine, need_public=not can_use_private_engines(user)
    )

    # Try to get subgraph from `chat_message.graph_data`.
    try:
        knowledge_graph = get_graph_data_from_chat_message(
            db_session, chat_message, engine_config
        )
        if knowledge_graph is not None:
            return knowledge_graph
    except Exception as error:
        logger.warning("Stored chat graph unavailable (%s)", type(error).__name__)
    # This is a read endpoint, including for public viewers. Reconstructing a
    # missing graph would call paid models outside generation admission.
    raise HTTPException(status_code=404, detail="Stored graph is unavailable")


def check_rag_required_config(session: Session) -> RequiredConfigStatus:
    """
    Check if the required configuration items have been configured, it any of them is
    missing, the RAG application can not complete its work.
    """
    has_default_llm = llm_repo.has_default(session)
    has_default_embedding_model = embedding_model_repo.has_default(session)
    has_default_chat_engine = chat_engine_repo.has_default(session)
    has_knowledge_base = session.scalar(select(func.count(DBKnowledgeBase.id))) > 0

    return RequiredConfigStatus(
        default_llm=has_default_llm,
        default_embedding_model=has_default_embedding_model,
        default_chat_engine=has_default_chat_engine,
        knowledge_base=has_knowledge_base,
    )


def check_rag_optional_config(session: Session) -> OptionalConfigStatus:
    from app.security.langfuse_settings import read_public_configuration

    config = read_public_configuration(session)
    langfuse = bool(
        config["configured"]
        and config["registered"]
        and config["public_key"]
        and not config["migration_required"]
    )
    default_reranker = session.scalar(select(func.count(DBRerankerModel.id))) > 0
    return OptionalConfigStatus(
        langfuse=langfuse,
        default_reranker=default_reranker,
    )


def check_rag_config_need_migration(
    session: Session, *, include_private: bool = False
) -> NeedMigrationStatus:
    stmt = select(ChatEngine.id).where(
        ChatEngine.deleted_at.is_(None),
        text(
            "JSON_EXTRACT(engine_options, '$.knowledge_base.linked_knowledge_bases') IS NULL AND "
            "JSON_EXTRACT(engine_options, '$.knowledge_base.linked_knowledge_base') IS NULL"
        ),
    )
    if not include_private:
        stmt = stmt.where(ChatEngine.is_public.is_(True))
    return NeedMigrationStatus(
        chat_engines_without_kb_configured=session.exec(stmt).all(),
    )


def read_chat_message_recommend_questions(
    db_session: Session, chat_message_id: int, *, for_update: bool = False
) -> List[str] | None:
    stmt = (
        select(RecommendQuestion.questions)
        .where(RecommendQuestion.chat_message_id == chat_message_id)
        .order_by(RecommendQuestion.id.desc())
        .limit(1)
    )
    if for_update:
        stmt = stmt.with_for_update()
    return db_session.exec(stmt).first()


def get_chat_message_recommend_questions(
    db_session: Session,
    chat_message: DBChatMessage,
    user: User | None = None,
    *,
    allow_generate: bool = False,
    refresh: bool = False,
    on_authorized: Callable[[], None] | None = None,
) -> List[str]:
    if not refresh:
        questions = read_chat_message_recommend_questions(db_session, chat_message.id)
        if questions is not None:
            return questions
    if not allow_generate:
        return []

    # Serialize writers even before there is a cached question row.
    db_session.exec(
        select(DBChatMessage.id)
        .where(DBChatMessage.id == chat_message.id)
        .with_for_update()
    ).one()
    if not refresh:
        questions = read_chat_message_recommend_questions(
            db_session, chat_message.id, for_update=True
        )
        if questions is not None:
            return questions

    # Bind to the chat's own engine, not a (reusable) engine name.
    chat_engine_config = ChatEngineConfig.from_engine(
        chat_message.chat.engine, need_public=not can_use_private_engines(user)
    )
    if not chat_engine_config.further_questions:
        return []
    if on_authorized:
        on_authorized()
    llm = chat_engine_config.get_llama_llm(db_session)

    prompt_template = SafePromptTemplate(
        chat_engine_config.llm.further_questions_prompt
    )
    recommend_questions = llm.predict(
        prompt_template,
        chat_message_content=chat_message.content[-40000:],
    )

    # check the output by if the output with format and the length
    if (
        "##" in recommend_questions
        or "**" in recommend_questions
        or any(len(q.strip()) > 500 for q in recommend_questions.splitlines())
    ):
        regenerate_content = f"""
        Please note that you are generating a question list. You previously generated it incorrectly; try again.
        ----------------------------------------
        {chat_message.content[-40000:]}
        """
        # with format or too long for per question, it's not a question list, generate again
        recommend_questions = llm.predict(
            prompt_template,
            chat_message_content=regenerate_content,
        )

    recommend_question_list = [
        question.strip()[:500]
        for question in recommend_questions.splitlines()
        if question.strip()
    ][:10]
    from app.security.generation import current_generation

    generation = current_generation.get()
    if generation:
        generation.check()
    # Preserve the previous cache if generation fails. Replacement and insertion
    # commit together while holding the message row lock (and, for requests,
    # the per-chat generation lease).
    db_session.exec(
        delete(RecommendQuestion).where(
            RecommendQuestion.chat_message_id == chat_message.id
        )
    )

    db_session.add(
        RecommendQuestion(
            chat_message_id=chat_message.id,
            questions=recommend_question_list,
        )
    )
    db_session.commit()

    return recommend_question_list
