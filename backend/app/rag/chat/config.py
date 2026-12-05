from app.security.prompt_template import validate_prompt
from app.security.external_engine import (
    validate_external_endpoint,
    validate_verification_endpoint,
)
from pydantic import Field, field_validator
from app.security.verification_credentials import (
    open_options,
    stored_options,
    VerificationCredentialError,
    SEALED_TOKEN,
    TOKEN,
    URL,
)

from fastapi import HTTPException
import dspy

from typing import Optional, List
from pydantic import BaseModel
from app.models.chat_engine import KnowledgeBaseOption
from sqlmodel import Session

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.llms.llm import LLM

from app.rag.chat.public_options import public_engine_options
from app.rag.postprocessors.metadata_post_filter import MetadataPostFilter
from app.rag.retrievers.chunk.schema import VectorSearchRetrieverConfig
from app.rag.retrievers.knowledge_graph.schema import KnowledgeGraphRetrieverConfig
from app.rag.llms.dspy import get_dspy_lm_by_llama_llm
from app.rag.llms.resolver import get_default_llm, resolve_llm
from app.rag.rerankers.resolver import get_default_reranker_model, resolve_reranker

from app.models import (
    LLM as DBLLM,
    RerankerModel as DBRerankerModel,
    KnowledgeBase,
    ChatEngine as DBChatEngine,
)
from app.repositories import chat_engine_repo, knowledge_base_repo
from app.rag.default_prompt import (
    DEFAULT_INTENT_GRAPH_KNOWLEDGE,
    DEFAULT_NORMAL_GRAPH_KNOWLEDGE,
    DEFAULT_CONDENSE_QUESTION_PROMPT,
    DEFAULT_TEXT_QA_PROMPT,
    DEFAULT_FURTHER_QUESTIONS_PROMPT,
    DEFAULT_GENERATE_GOAL_PROMPT,
    DEFAULT_CLARIFYING_QUESTION_PROMPT,
)


class LLMOption(BaseModel):
    @field_validator("*", mode="after")
    @classmethod
    def validate_templates(cls, value):
        return validate_prompt(value)

    intent_graph_knowledge: str = DEFAULT_INTENT_GRAPH_KNOWLEDGE
    normal_graph_knowledge: str = DEFAULT_NORMAL_GRAPH_KNOWLEDGE
    condense_question_prompt: str = DEFAULT_CONDENSE_QUESTION_PROMPT
    clarifying_question_prompt: str = DEFAULT_CLARIFYING_QUESTION_PROMPT
    text_qa_prompt: str = DEFAULT_TEXT_QA_PROMPT
    further_questions_prompt: str = DEFAULT_FURTHER_QUESTIONS_PROMPT
    generate_goal_prompt: str = DEFAULT_GENERATE_GOAL_PROMPT


class VectorSearchOption(VectorSearchRetrieverConfig):
    pass


class KnowledgeGraphOption(KnowledgeGraphRetrieverConfig):
    enabled: bool = True
    using_intent_search: bool = True


class ExternalChatEngine(BaseModel):
    # TODO: add enable flag for this config.
    stream_chat_api_url: str = None

    _validate_endpoint = field_validator("stream_chat_api_url")(
        validate_external_endpoint
    )


class ChatEngineConfig(BaseModel):
    external_engine_config: Optional[ExternalChatEngine] = None

    llm: LLMOption = LLMOption()

    knowledge_base: KnowledgeBaseOption = KnowledgeBaseOption()
    knowledge_graph: KnowledgeGraphOption = KnowledgeGraphOption()
    vector_search: VectorSearchOption = VectorSearchOption()

    refine_question_with_kg: bool = True
    clarify_question: bool = False
    further_questions: bool = False

    post_verification_url: Optional[str] = None
    post_verification_token: Optional[str] = Field(default=None, repr=False)
    hide_sources: bool = False

    _validate_verification = field_validator("post_verification_url")(
        validate_verification_endpoint
    )

    _db_chat_engine: Optional[DBChatEngine] = None
    _db_llm: Optional[DBLLM] = None
    _db_fast_llm: Optional[DBLLM] = None
    _db_reranker: Optional[DBRerankerModel] = None

    @property
    def is_external_engine(self) -> bool:
        return bool(
            self.external_engine_config
            and self.external_engine_config.stream_chat_api_url
        )

    def get_db_chat_engine(self) -> Optional[DBChatEngine]:
        return self._db_chat_engine

    def get_linked_knowledge_base(self, session: Session) -> KnowledgeBase | None:
        if not self.knowledge_base:
            return None
        ids = self.knowledge_base.ids()
        return knowledge_base_repo.must_get(session, ids[0]) if ids else None

    @classmethod
    def load_from_db(
        cls, session: Session, engine_name: str, *, need_public: bool = False
    ) -> "ChatEngineConfig":
        if not engine_name or engine_name == "default":
            db_chat_engine = chat_engine_repo.get_default_engine(
                session, need_public=need_public
            )
        else:
            db_chat_engine = chat_engine_repo.get_engine_by_name(
                session, engine_name, need_public=need_public
            )

        return cls.from_engine(db_chat_engine, need_public=need_public)

    @classmethod
    def from_engine(
        cls, db_chat_engine: DBChatEngine | None, *, need_public: bool
    ) -> "ChatEngineConfig":
        if (
            not db_chat_engine
            or db_chat_engine.deleted_at
            or (need_public and not db_chat_engine.is_public)
        ):
            raise HTTPException(status_code=404, detail="Chat engine not found")
        try:
            options = stored_options(db_chat_engine.engine_options)
        except VerificationCredentialError as error:
            raise HTTPException(409, str(error)) from None
        try:
            validate_verification_endpoint(options.get(URL))
        except ValueError:
            # Removing a verifier from deployment policy disables this optional step.
            options = {
                k: v for k, v in options.items() if k not in (URL, SEALED_TOKEN, TOKEN)
            }
        if options.get(TOKEN) or SEALED_TOKEN in options:
            try:
                options = open_options(db_chat_engine.id, options)
            except VerificationCredentialError:
                # Chat remains available while verification awaits migration or repair.
                options = {
                    k: v for k, v in options.items() if k not in (SEALED_TOKEN, TOKEN)
                }
                options[URL] = None
        obj = cls.model_validate(options)
        obj._db_chat_engine = db_chat_engine
        obj._db_llm = db_chat_engine.llm
        obj._db_fast_llm = db_chat_engine.fast_llm
        obj._db_reranker = db_chat_engine.reranker
        return obj

    def get_llama_llm(self, session: Session) -> LLM:
        if not self._db_llm:
            return get_default_llm(session)
        return resolve_llm(
            self._db_llm.provider,
            self._db_llm.model,
            self._db_llm.config,
            self._db_llm.credentials,
        )

    def get_dspy_lm(self, session: Session) -> dspy.LM:
        llama_llm = self.get_llama_llm(session)
        return get_dspy_lm_by_llama_llm(llama_llm)

    def get_fast_llama_llm(self, session: Session) -> LLM:
        if not self._db_fast_llm:
            return get_default_llm(session)
        return resolve_llm(
            self._db_fast_llm.provider,
            self._db_fast_llm.model,
            self._db_fast_llm.config,
            self._db_fast_llm.credentials,
        )

    def get_fast_dspy_lm(self, session: Session) -> dspy.LM:
        llama_llm = self.get_fast_llama_llm(session)
        return get_dspy_lm_by_llama_llm(llama_llm)

    # FIXME: Reranker top_n should be config in the retrieval config.
    def get_reranker(
        self, session: Session, top_n: int = None
    ) -> Optional[BaseNodePostprocessor]:
        if not self._db_reranker:
            return get_default_reranker_model(session, top_n)

        top_n = self._db_reranker.top_n if top_n is None else top_n
        return resolve_reranker(
            self._db_reranker.provider,
            self._db_reranker.model,
            top_n,
            self._db_reranker.config,
            self._db_reranker.credentials,
        )

    def get_metadata_filter(self) -> BaseNodePostprocessor:
        return MetadataPostFilter(self.vector_search.metadata_filters)

    def get_knowledge_bases(self, db_session: Session) -> List[KnowledgeBase]:
        if not self.knowledge_base:
            return []
        return knowledge_base_repo.get_by_ids(db_session, self.knowledge_base.ids())

    def screenshot(self) -> dict:
        return public_engine_options(self.model_dump())
