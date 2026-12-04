from unittest.mock import Mock

import pytest
from llama_index.core.embeddings import MockEmbedding
from sqlmodel import Session

from app.models import Entity as StoredEntity
from app.rag.knowledge_graph.graph_store.tidb_graph_store import TiDBGraphStore
from app.rag.knowledge_graph.schema import Entity


@pytest.mark.parametrize(
    ("incoming", "should_merge"),
    [
        ({"tags": ["sql", "db"], "source": {"version": 1}}, False),
        ({"source": {"version": 2}, "tags": ["sql", "db"]}, True),
        ({"source": {"version": True}, "tags": ["sql", "db"]}, True),
        ({"source": {"version": 1}, "tags": ["db", "sql"]}, True),
    ],
)
def test_graph_entity_metadata(incoming, should_merge):
    stored = StoredEntity(
        name="TiDB",
        description="database",
        meta={"source": {"version": 1}, "tags": ["sql", "db"]},
    )
    entity = Entity(name=stored.name, description=stored.description, metadata=incoming)
    session = Mock(spec=Session)
    query = session.query.return_value
    query.filter.return_value = query
    query.prefix_with.return_value = query
    query.order_by.return_value = query
    query.first.return_value = (stored, 0.0)
    store = TiDBGraphStore(
        dspy_lm=None, session=session, embed_model=MockEmbedding(embed_dim=3)
    )
    merge = Mock(return_value=entity)
    store._try_merge_entities = merge

    assert store.get_or_create_entity(entity, commit=False) is stored
    if should_merge:
        merge.assert_called_once()
        session.flush.assert_called_once()
        assert stored.meta == incoming
    else:
        merge.assert_not_called()
        session.add.assert_not_called()
