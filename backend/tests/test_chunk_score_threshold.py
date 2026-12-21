from unittest.mock import Mock

import pytest
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from app.rag.retrievers.chunk import simple_retriever
from app.rag.retrievers.chunk.schema import RerankerConfig, VectorSearchRetrieverConfig


@pytest.mark.parametrize(
    "threshold, expected",
    [(None, [0.8, 0.0, -0.1]), (0.0, [0.8, 0.0]), (0.8, [0.8]), (0.9, [])],
)
def test_score_threshold_uses_reranked_scores(monkeypatch, threshold, expected):
    for name in ("get_kb_chunk_model", "get_kb_embed_model", "TiDBVectorStore"):
        monkeypatch.setattr(simple_retriever, name, Mock())
    monkeypatch.setattr(simple_retriever.knowledge_base_repo, "must_get", Mock())
    reranker = Mock()
    reranker.postprocess_nodes.return_value = [
        NodeWithScore(node=TextNode(text=str(score)), score=score)
        for score in (0.8, 0.0, -0.1)
    ]
    monkeypatch.setattr(
        simple_retriever, "resolve_reranker_by_id", Mock(return_value=reranker)
    )
    retriever = simple_retriever.ChunkSimpleRetriever(
        knowledge_base_id=1,
        config=VectorSearchRetrieverConfig(
            score_threshold=threshold, reranker=RerankerConfig(model_id=1)
        ),
    )
    monkeypatch.setattr(
        retriever, "_build_node_list_from_query_result", Mock(return_value=[])
    )
    nodes = retriever._retrieve(QueryBundle("query", embedding=[1.0]))
    assert [node.score for node in nodes] == expected
