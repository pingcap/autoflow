from typing import Annotated, List, Optional
from pydantic import BaseModel, Field, model_validator

from app.rag.retrievers.knowledge_graph.schema import (
    KnowledgeGraphRetrieverConfig,
)


class SynopsisEntityCreate(BaseModel):
    name: str
    description: str
    topic: str
    meta: dict
    entities: List[int] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_entities(self):
        if len(self.entities) == 0:
            raise ValueError("Entities list should not be empty")
        return self


class EntityUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    meta: Optional[dict] = None


class RelationshipUpdate(BaseModel):
    description: Optional[str] = None
    meta: Optional[dict] = None
    weight: Optional[int] = None


GraphQuery = Annotated[str, Field(min_length=1, max_length=8192)]
GraphDepth = Annotated[int, Field(ge=0, le=3)]
GraphResultCount = Annotated[int, Field(ge=1, le=100)]
GraphIDs = Annotated[list[int], Field(min_length=1, max_length=100)]
SimilarityThreshold = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class GraphSearchRequest(BaseModel):
    query: GraphQuery
    include_meta: bool = True
    depth: GraphDepth = 2
    with_degree: bool = True
    relationship_meta_filters: dict = {}


# Knowledge Graph Retrieval


class GraphSearchRetrieverConfig(KnowledgeGraphRetrieverConfig):
    depth: GraphDepth = 2


class KBKnowledgeGraphRetrievalConfig(BaseModel):
    knowledge_graph: GraphSearchRetrieverConfig


class KBRetrieveKnowledgeGraphRequest(BaseModel):
    query: GraphQuery
    llm_id: int
    retrieval_config: KBKnowledgeGraphRetrievalConfig


### Experimental


class KnowledgeRequest(BaseModel):
    query: GraphQuery
    similarity_threshold: SimilarityThreshold = 0.55
    top_k: GraphResultCount = 10


class KnowledgeNeighborRequest(BaseModel):
    entities_ids: GraphIDs
    query: GraphQuery
    max_depth: GraphDepth = 1
    max_neighbors: GraphResultCount = 20
    similarity_threshold: SimilarityThreshold = 0.55


class KnowledgeChunkRequest(BaseModel):
    relationships_ids: GraphIDs
