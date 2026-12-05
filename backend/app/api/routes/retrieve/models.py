from typing import Optional

from pydantic import BaseModel, Field, field_validator

from app.api.retrieval_limits import (
    GraphDepth,
    GraphQuery,
    GraphResultCount,
    OversamplingFactor,
)

from app.rag.retrievers.knowledge_graph.schema import (
    KnowledgeGraphRetrieverConfig,
)
from app.rag.retrievers.chunk.schema import RerankerConfig, VectorSearchRetrieverConfig
from app.rag.retrievers.multiple_knowledge_base import FusionRetrievalBaseConfig


class RetrievalRerankerConfig(RerankerConfig):
    top_n: GraphResultCount = 10


class RetrievalVectorConfig(VectorSearchRetrieverConfig):
    top_k: GraphResultCount = 10
    similarity_top_k: Optional[GraphResultCount] = None
    oversampling_factor: Optional[OversamplingFactor] = 5
    reranker: Optional[RetrievalRerankerConfig] = None

    @field_validator("oversampling_factor")
    @classmethod
    def default_oversampling_factor(cls, value):
        return 5 if value is None else value


class GraphSearchRetrieverConfig(KnowledgeGraphRetrieverConfig):
    depth: GraphDepth = 2


class FusionRequestConfig(FusionRetrievalBaseConfig):
    knowledge_base_ids: list[int] = Field(min_length=1, max_length=10)


# Chunks retrieval


class ChunkRetrievalConfig(FusionRequestConfig):
    full_documents: Optional[bool] = False
    vector_search: RetrievalVectorConfig


class ChunksRetrievalRequest(BaseModel):
    query: GraphQuery
    retrieval_config: ChunkRetrievalConfig


## Knowledge Graph retrieval


class KnowledgeGraphRetrievalConfig(FusionRequestConfig):
    knowledge_graph: GraphSearchRetrieverConfig


class KnowledgeGraphRetrievalRequest(BaseModel):
    query: GraphQuery
    retrieval_config: KnowledgeGraphRetrievalConfig
