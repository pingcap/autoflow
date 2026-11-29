from uuid import UUID
from typing import Optional
from pydantic import BaseModel

from app.api.retrieval_limits import GraphQuery, GraphResultCount, OversamplingFactor
from app.api.admin_routes.embedding_model.models import EmbeddingModelItem
from app.rag.llms.provider import LLMProvider


class LLMDescriptor(BaseModel):
    id: int
    name: str
    provider: LLMProvider
    model: str
    is_default: bool


class EmbeddingModelDescriptor(EmbeddingModelItem):
    pass


class UserDescriptor(BaseModel):
    id: UUID
    email: str


class KnowledgeBaseDescriptor(BaseModel):
    id: int
    name: str

    def __hash__(self):
        return hash(self.id)


class DataSourceDescriptor(BaseModel):
    id: int
    name: str


class ChatEngineDescriptor(BaseModel):
    id: int
    name: str
    is_default: bool


class ChatEngineBasedRetrieveRequest(BaseModel):
    query: GraphQuery
    chat_engine: Optional[str] = "default"
    top_k: Optional[GraphResultCount] = 5
    similarity_top_k: Optional[GraphResultCount] = None
    oversampling_factor: Optional[OversamplingFactor] = 5
    refine_question_with_kg: Optional[bool] = False
