from uuid import uuid4

import pytest
from tidb_vector.sqlalchemy import VectorAdaptor

from autoflow.knowledge_base.base import KnowledgeBase
from autoflow.storage.doc_store.tidb_doc_store import dynamic_create_models as document_models
from autoflow.storage.graph_store.tidb_graph_store import (
    TiDBGraphStore,
    dynamic_create_models as graph_models,
)
from autoflow.storage.graph_store.types import EntityDegree
from autoflow.storage.namespace import namespace_suffix


@pytest.mark.parametrize("namespace", [None, "", "sandbox_03", "team-03", "文档", "n" * 50])
def test_namespace_preserves_supported_names(namespace):
    assert namespace_suffix(namespace, "relationships") == (f"_{namespace}" if namespace else "")


@pytest.mark.parametrize("namespace", ["n" * 55, "two words", "db.schema", "line\nbreak"])
@pytest.mark.parametrize("models", [document_models, graph_models])
def test_both_stores_validate_before_creating_models(namespace, models):
    with pytest.raises(ValueError, match="namespace"):
        models(namespace=namespace, vector_dims=3)


@pytest.mark.parametrize(("models", "prefix", "maximum"), [
    (document_models, "documents", 54),
    (graph_models, "relationships", 50),
])
def test_names_fit_tidb_identifier_limit(models, prefix, maximum):
    names = {model.__tablename__ for model in models(namespace="z" * maximum, vector_dims=3)}
    assert prefix + "_" + "z" * maximum in names
    assert max(map(len, names)) == 64
    with pytest.raises(ValueError, match="namespace"):
        models(namespace="z" * (maximum + 1), vector_dims=3)


def test_knowledge_base_rejects_oversize_namespace_before_opening_a_store():
    with pytest.raises(ValueError, match="namespace"):
        KnowledgeBase(namespace="z" * 51, index_methods=[])


def test_namespaced_graph_degrees_match_individual_counts(tidb_client, monkeypatch):
    namespace = "test-degrees-" + uuid4().hex
    # Relational degree queries need no approximate-nearest-neighbor index or TiFlash replica.
    with monkeypatch.context() as setup:
        setup.setattr(VectorAdaptor, "create_vector_index", lambda *args: None)
        store = TiDBGraphStore(client=tidb_client, namespace=namespace, vector_dims=3)
    try:
        first, second, isolated = [
            store.create_entity(name=name, description=name, embedding=[1, 0, 0])
            for name in ["first", "second", "isolated"]
        ]
        for target in [second, first]:
            store.create_relationship(first, target, description="edge", embedding=[1, 0, 0])
        entities = [first.id, second.id, isolated.id]
        degrees = store.calc_entities_degrees([*entities, first.id, uuid4()])
        assert set(degrees) == set(entities)
        for entity in entities:
            assert degrees[entity] == EntityDegree(
                in_degree=store.calc_entity_in_degree(entity),
                out_degree=store.calc_entity_out_degree(entity),
                degrees=store.calc_entity_degree(entity),
            )
        assert degrees[isolated.id].degrees == 0
        assert store.calc_entities_degrees([]) == {}
    finally:
        store.drop()
