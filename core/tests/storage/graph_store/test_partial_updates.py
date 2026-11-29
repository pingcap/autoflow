from types import MethodType, SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from autoflow.storage.graph_store.tidb_graph_store import TiDBGraphStore
from autoflow.storage.graph_store.types import EntityUpdate, RelationshipUpdate


def graph_store():
    source = SimpleNamespace(id=uuid4(), name="source", description="before")
    target = SimpleNamespace(id=uuid4(), name="target", description="unchanged")
    relation = SimpleNamespace(id=uuid4(), source_entity=source, target_entity=target, description="connects")
    store = Mock()
    store.update_relationship = MethodType(TiDBGraphStore.update_relationship, store)
    store.list_relationships.return_value = [relation]
    store._entity_table.get.return_value = source
    store._entity_table.update.side_effect = lambda values, filters: vars(source).update(values)
    store._get_entity_embedding.return_value = [1.0]
    store._get_relationship_embedding.return_value = [2.0]
    return store, source, relation


def test_editing_an_entity_preserves_connected_relationship_text():
    store, entity, relation = graph_store()
    TiDBGraphStore.update_entity(store, entity, EntityUpdate(description="after"))
    store._get_entity_embedding.assert_called_once_with("source", "after")
    store._get_relationship_embedding.assert_called_once_with("source", "after", "target", "unchanged", "connects")
    store._relationship_table.update.assert_called_once_with(values={"embedding": [2.0]}, filters={"id": relation.id})


def test_relationship_embedding_uses_the_new_explicit_description():
    store, _, relation = graph_store()
    store.update_relationship(relation, RelationshipUpdate(description="changed"))
    store._get_relationship_embedding.assert_called_once_with("source", "before", "target", "unchanged", "changed")
    store._relationship_table.update.assert_called_once_with(
        values={"description": "changed", "embedding": [2.0]}, filters={"id": relation.id}
    )
