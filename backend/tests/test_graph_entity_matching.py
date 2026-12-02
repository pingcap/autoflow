import pytest
from llama_index.core.embeddings import MockEmbedding
from sqlmodel import Session, create_engine, select

from app.models import EntityType
from app.models.entity import get_dynamic_entity_model
from app.rag.indices.knowledge_graph.graph_store.tidb_graph_store import TiDBGraphStore
from app.rag.indices.knowledge_graph.schema import Entity, SynopsisEntity, SynopsisInfo


@pytest.mark.parametrize("synopsis_first", [True, False])
def test_entity_matching_keeps_both_name_and_type(synopsis_first):
    engine = create_engine("sqlite://")
    model = get_dynamic_entity_model(2, "matching")
    with engine.begin() as conn:
        # MockEmbedding emits the same vector for each input.
        conn.connection.driver_connection.create_function(
            "VEC_COSINE_DISTANCE", 2, lambda left, right: 0.0
        )
        model.__table__.create(conn)
    with Session(engine) as session:
        store = TiDBGraphStore(
            knowledge_base=None,
            dspy_lm=None,
            entity_db_model=model,
            relationship_db_model=None,
            chunk_db_model=None,
            session=session,
            embed_model=MockEmbedding(embed_dim=2),
        )
        original = Entity(name="Catalog", description="An index", metadata={})
        synopsis = SynopsisEntity(
            **original.model_dump(), group_info=SynopsisInfo(topic="Index", entities=[])
        )
        other = original.model_copy(update={"name": "Directory"})
        inputs = (
            [synopsis, original, other]
            if synopsis_first
            else [original, synopsis, other]
        )
        ids = [store.get_or_create_entity(item, commit=False).id for item in inputs]
        session.commit()
        assert len(set(ids)) == 3
        assert [store.get_or_create_entity(item).id for item in inputs] == ids
        types = session.exec(select(model.name, model.entity_type)).all()
        assert set(types) == {
            ("Catalog", EntityType.original),
            ("Catalog", EntityType.synopsis),
            ("Directory", EntityType.original),
        }
    engine.dispose()
