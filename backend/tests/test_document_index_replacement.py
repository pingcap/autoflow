from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from llama_index.core.embeddings import MockEmbedding
from llama_index.llms.openai import OpenAI
from sqlalchemy import event
from sqlmodel import Session, create_engine, select, update

from app.models import Document, DocIndexTaskStatus
from app.models.knowledge_base import IndexMethod
from app.models.index_result import IndexFailure
from app.rag.build_index import IndexService
from app.rag.indices.knowledge_graph.graph_store.tidb_graph_store import TiDBGraphStore
from app.repositories.graph import get_kb_graph_repo
from app.tasks import build_index
from app.types import MimeTypes


@pytest.fixture
def index(monkeypatch):
    db = create_engine("sqlite://")
    kb = SimpleNamespace(
        id=147,
        embedding_model=SimpleNamespace(vector_dimension=3),
        chunking_config={"chunk_size": 12, "chunk_overlap": 1},
        index_methods=[IndexMethod.KNOWLEDGE_GRAPH],
    )
    graph = get_kb_graph_repo(kb)
    with db.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE knowledge_bases (id integer PRIMARY KEY, deleted_at datetime)"
        )
        conn.exec_driver_sql("INSERT INTO knowledge_bases VALUES (147, NULL)")
        conn.exec_driver_sql("""
            CREATE TABLE documents (id integer PRIMARY KEY, knowledge_base_id integer, data_source_id integer,
                index_status varchar(32), index_result text, updated_at datetime, created_at datetime,
                name varchar(256), hash varchar(32), content text, mime_type varchar(128),
                source_uri varchar(512), meta json, last_modified_at datetime)
        """)
        for model in (graph.chunk_model, graph.entity_model, graph.relationship_model):
            model.__table__.create(conn)
    doc = Document(
        id=12,
        knowledge_base_id=kb.id,
        index_status=DocIndexTaskStatus.RUNNING,
        index_result="first",
        name="sample",
        hash="sample",
        content="Apple trees grow here. Pear trees grow there. Plums grow next to them.",
        mime_type=MimeTypes.PLAIN_TXT,
        source_uri="sample.txt",
        meta={},
    )
    with Session(db, expire_on_commit=False) as session:
        session.add(doc)
        session.commit()
    embed = MockEmbedding(embed_dim=3)
    llm = OpenAI(api_key="local-test-only")
    service = IndexService(llm, embed, kb)
    monkeypatch.setattr(build_index, "engine", db)
    monkeypatch.setattr(build_index.knowledge_base_repo, "must_get", lambda s, i: kb)
    monkeypatch.setattr(build_index, "get_kb_llm", lambda *args: llm)
    monkeypatch.setattr(build_index, "get_kb_embed_model", lambda *args: embed)
    queued = Mock()
    monkeypatch.setattr(build_index.build_kg_index_for_chunk, "delay", queued)
    yield SimpleNamespace(
        db=db, kb=kb, doc=doc, service=service, graph=graph, queued=queued
    )
    db.dispose()


def publish(index, attempt):
    with Session(index.db) as session:
        return index.service.build_vector_index_for_document(
            session, index.doc, attempt
        )


def running(index, attempt):
    with Session(index.db) as session:
        session.exec(
            update(Document)
            .where(Document.id == index.doc.id)
            .values(index_status=DocIndexTaskStatus.RUNNING, index_result=attempt)
        )
        session.commit()


def rows(index):
    model = index.graph.chunk_model
    with Session(index.db) as session:
        return session.exec(
            select(model.id, model.text, model.source_uri)
            .where(model.document_id == index.doc.id)
            .order_by(model.text)
        ).all()


def test_rebuild_replaces_only_this_document_and_enqueues_new_graph_work(index):
    assert publish(index, "first")
    before = rows(index)
    assert len(before) > 1
    # Two legacy copies of an existing chunk, along with an unrelated document.
    graph = index.graph
    with Session(index.db) as session:
        session.add(
            Document(
                id=13,
                knowledge_base_id=index.kb.id,
                hash="other",
                name="other",
                content="Another document",
                mime_type=MimeTypes.PLAIN_TXT,
                source_uri="other.txt",
            )
        )
        session.flush()
        other_id = uuid4()
        for doc_id, chunk_id in [(12, uuid4()), (12, uuid4()), (13, other_id)]:
            session.add(
                graph.chunk_model(
                    id=chunk_id,
                    document_id=doc_id,
                    text="separate",
                    hash="stored",
                    source_uri="old.txt",
                    embedding=[1.0, 0.0, 0.0],
                )
            )
        session.flush()
        for entity_id in [1, 2]:
            session.add(
                graph.entity_model(
                    id=entity_id,
                    name=f"entity{entity_id}",
                    description="sample",
                    description_vec=[1.0, 0.0, 0.0],
                    meta_vec=[1.0, 0.0, 0.0],
                )
            )
        session.flush()
        for rel_id, chunk_id in [(1, before[0].id), (2, other_id)]:
            session.add(
                graph.relationship_model(
                    id=rel_id,
                    chunk_id=chunk_id,
                    description="sample",
                    source_entity_id=1,
                    target_entity_id=2,
                    description_vec=[1.0, 0.0, 0.0],
                )
            )
        # A pre-migration edge carries its source only in JSON.
        session.add(
            graph.relationship_model(
                id=3,
                meta={"chunk_id": str(before[0].id)},
                description="older",
                source_entity_id=1,
                target_entity_id=2,
                description_vec=[1.0, 0.0, 0.0],
            )
        )
        session.exec(
            update(Document)
            .where(Document.id == 12)
            .values(index_status=DocIndexTaskStatus.PENDING)
        )
        session.commit()

    build_index.build_index_for_document.run(index.kb.id, 12)
    rebuilt = rows(index)
    assert [(r.text, r.source_uri) for r in rebuilt] == [
        (r.text, "sample.txt") for r in before
    ]
    assert set(r.id for r in rebuilt).isdisjoint(r.id for r in before)
    assert {(index.kb.id, r.id) for r in rebuilt} == {
        c.args for c in index.queued.call_args_list
    }
    with Session(index.db) as session:
        assert session.exec(select(graph.relationship_model.id)).all() == [2]
        assert (
            session.exec(
                select(graph.chunk_model.id).where(graph.chunk_model.document_id == 13)
            ).one()
            == other_id
        )
        assert session.exec(select(graph.entity_model.id)).all() == [1, 2]
        assert session.exec(
            select(Document.index_status, Document.index_result).where(
                Document.id == 12
            )
        ).one() == (DocIndexTaskStatus.COMPLETED, None)

    # An extraction for the retired chunk finishing late cannot publish any graph data.
    with Session(index.db) as session:
        store = TiDBGraphStore(
            index.kb,
            None,
            graph.entity_model,
            graph.relationship_model,
            graph.chunk_model,
            session=session,
            embed_model=MockEmbedding(embed_dim=3),
        )
        store.save(
            before[0].id.hex, SimpleNamespace(empty=False), SimpleNamespace(empty=False)
        )


def test_superseded_attempt_and_failed_insert_preserve_previous_index(index):
    assert publish(index, "first")
    before = rows(index)
    running(index, "retry")
    assert not publish(index, "first")
    assert rows(index) == before

    # Exercise rollback after the first database batch has already been stored.
    index.doc.content = " ".join(
        f"Sample number {number} grows here." for number in range(500)
    )
    inserted_batches = 0

    def fail_insert(conn, cursor, statement, parameters, context, executemany):
        nonlocal inserted_batches
        if statement.lower().startswith(
            f"insert into {index.graph.chunk_model.__tablename__}"
        ):
            inserted_batches += 1
            if inserted_batches == 2:
                raise RuntimeError("interrupted publication")

    event.listen(index.db, "before_cursor_execute", fail_insert)
    try:
        with pytest.raises(RuntimeError, match="interrupted publication"):
            publish(index, "retry")
    finally:
        event.remove(index.db, "before_cursor_execute", fail_insert)
    assert rows(index) == before
    with Session(index.db) as session:
        assert session.exec(
            select(Document.index_status, Document.index_result).where(
                Document.id == 12
            )
        ).one() == (DocIndexTaskStatus.RUNNING, "retry")
    assert inserted_batches == 2
    assert publish(index, "retry")
    assert len(rows(index)) > 128


def test_embedding_failure_preserves_old_chunks_and_marks_attempt_failed(
    index, monkeypatch, caplog
):
    assert publish(index, "first")
    before = rows(index)
    with Session(index.db) as session:
        session.exec(
            update(Document)
            .where(Document.id == 12)
            .values(index_status=DocIndexTaskStatus.PENDING)
        )
        session.commit()

    def unavailable(*args, **kwargs):
        raise RuntimeError("embedding service unavailable")

    monkeypatch.setattr(MockEmbedding, "get_text_embedding_batch", unavailable)
    build_index.build_index_for_document.run(index.kb.id, 12)
    assert rows(index) == before
    index.queued.assert_not_called()
    with Session(index.db) as session:
        status, result = session.exec(
            select(Document.index_status, Document.index_result).where(
                Document.id == 12
            )
        ).one()
        assert (status, result) == (DocIndexTaskStatus.FAILED, IndexFailure.UNKNOWN)
        assert "embedding service unavailable" not in caplog.text


def test_graph_failure_writes_and_logs_only_a_safe_category(index, monkeypatch, caplog):
    assert publish(index, "first")
    chunk_id = rows(index)[0].id

    def unavailable(*args, **kwargs):
        raise TimeoutError("private-graph-fixture")

    monkeypatch.setattr(IndexService, "build_kg_index_for_chunk", unavailable)
    build_index.build_kg_index_for_chunk.run(index.kb.id, chunk_id)
    chunk = index.graph.chunk_model
    with Session(index.db) as session:
        status, result = session.exec(
            select(chunk.index_status, chunk.index_result).where(chunk.id == chunk_id)
        ).one()
        assert status == "failed" and result == IndexFailure.TIMEOUT
    assert str(chunk_id) in caplog.text and "private-graph-fixture" not in caplog.text


@pytest.mark.parametrize("retryable", [True, False])
def test_model_initialization_hides_provider_values(
    index, monkeypatch, caplog, retryable
):
    from celery.exceptions import Retry

    with Session(index.db) as session:
        session.exec(
            update(Document)
            .where(Document.id == 12)
            .values(index_status=DocIndexTaskStatus.PENDING)
        )
        session.commit()

    def unavailable(*args, **kwargs):
        if retryable:
            raise ValueError("private-bootstrap-fixture")
        raise TimeoutError("private-startup-fixture")

    monkeypatch.setattr(build_index, "get_kb_llm", unavailable)
    monkeypatch.setattr(
        build_index.build_index_for_document, "retry", Mock(side_effect=Retry())
    )
    if retryable:
        with pytest.raises(Retry) as exc:
            build_index.build_index_for_document.run(index.kb.id, 12)
        assert exc.value.__context__ is None
    else:
        build_index.build_index_for_document.run(index.kb.id, 12)
        with Session(index.db) as session:
            assert (
                session.exec(
                    select(Document.index_result).where(Document.id == 12)
                ).one()
                == IndexFailure.TIMEOUT
            )
    assert "private-" not in caplog.text


@pytest.mark.parametrize("content", ["", "  \n\n\t"])
def test_empty_document_reports_ocr_hint_before_model_setup(
    index, monkeypatch, content
):
    with Session(index.db) as session:
        session.exec(
            update(Document)
            .where(Document.id == 12)
            .values(content=content, index_status=DocIndexTaskStatus.PENDING)
        )
        session.commit()

    get_llm = Mock()
    monkeypatch.setattr(build_index, "get_kb_llm", get_llm)
    build_index.build_index_for_document.run(index.kb.id, 12)

    get_llm.assert_not_called()
    index.queued.assert_not_called()
    with Session(index.db) as session:
        status, result = session.exec(
            select(Document.index_status, Document.index_result).where(
                Document.id == 12
            )
        ).one()
        assert status == DocIndexTaskStatus.FAILED
        assert result == IndexFailure.EMPTY_DOCUMENT
        assert "OCR" in result
