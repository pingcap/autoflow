from pydantic import BaseModel

from app.api.retrieval_limits import GraphQuery
from app.api.routes.retrieve.models import RetrievalVectorConfig


class KBChunkRetrievalConfig(BaseModel):
    vector_search: RetrievalVectorConfig
    # TODO: add fulltext and knowledge graph search config


class KBRetrieveChunksRequest(BaseModel):
    query: GraphQuery
    retrieval_config: KBChunkRetrievalConfig
