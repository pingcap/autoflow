from uuid import uuid4

import pytest
from pydantic import TypeAdapter
from sqlalchemy.exc import StatementError

from app.api.admin_routes.knowledge_base.document.models import DocumentItem
from app.api.admin_routes.knowledge_base.models import (
    ChunkItem,
    KGIndexError,
    VectorIndexError,
)
from app.models import Document
from app.models.index_result import (
    IN_PROGRESS,
    IndexFailure,
    PublicIndexResult,
    index_failure,
)


@pytest.mark.parametrize(
    "model,field",
    [
        (Document, "index_result"),
        (DocumentItem, "index_result"),
        (ChunkItem, "index_result"),
        (VectorIndexError, "error"),
        (KGIndexError, "error"),
    ],
)
def test_response_models_hide_legacy_diagnostics(model, field):
    value = "Traceback: private-index-fixture"
    item = model.model_construct(**{field: value})
    assert item.model_dump(mode="json", include={field}) == {
        field: IndexFailure.UNKNOWN.value
    }
    assert getattr(item, field) == value


def test_safe_results_round_trip_without_exposing_the_running_attempt():
    adapter = TypeAdapter(PublicIndexResult)
    for value in [None, IN_PROGRESS, *IndexFailure]:
        assert adapter.dump_python(value) == value
    assert adapter.dump_python(f"Indexing document ({uuid4()})") == IN_PROGRESS
    assert (
        adapter.dump_python("Indexing document (private-fixture)")
        == IndexFailure.UNKNOWN
    )
    error = StatementError(
        "private-message",
        "private-query",
        {"param": "private-value"},
        ValueError("private-driver-error"),
    )
    assert index_failure(error) == IndexFailure.STORAGE


def test_document_detail_http_hides_an_existing_traceback(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.api.admin_routes.knowledge_base.document import routes
    from app.api.deps import current_superuser, get_db_session

    document = Document(
        id=12,
        knowledge_base_id=7,
        hash="sample",
        name="sample",
        content="document",
        mime_type="text/plain",
        source_uri="sample.txt",
        index_result="private-legacy-traceback",
    )
    monkeypatch.setattr(
        routes.document_repo, "require_in_knowledge_base", lambda *a, **k: [document]
    )
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[current_superuser] = lambda: object()
    app.dependency_overrides[get_db_session] = lambda: object()
    response = TestClient(app).get("/admin/knowledge_bases/7/documents/12")
    assert response.status_code == 200
    assert response.json()["index_result"] == IndexFailure.UNKNOWN
    assert "private-legacy" not in response.text
