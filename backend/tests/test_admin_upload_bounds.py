from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from app.api import deps
from app.api.admin_routes import upload
from app.core.config import settings
from app.models import Upload, User


@pytest.fixture
def batch(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    User.__table__.create(engine)
    Upload.__table__.create(engine)
    monkeypatch.setattr(settings, "LOCAL_FILE_STORAGE_PATH", str(tmp_path))
    monkeypatch.setattr(settings, "UPLOAD_MAX_REQUEST_BYTES", 4096)
    monkeypatch.setattr(settings, "UPLOAD_MAX_FILES", 2)
    monkeypatch.setattr(
        upload, "SiteSetting", SimpleNamespace(max_upload_file_size=256)
    )
    app = FastAPI()
    app.include_router(upload.router)

    def get_session():
        with Session(engine) as session:
            yield session

    user = SimpleNamespace(id=uuid4(), is_superuser=True)
    app.dependency_overrides[deps.get_db_session] = get_session
    app.dependency_overrides[deps.knowledge_base_operator] = lambda: user
    with TestClient(app) as client:
        yield client, engine, tmp_path
    engine.dispose()


def test_batch_roundtrip_and_multipart_contract(batch):
    client, engine, root = batch
    schema = client.get("/openapi.json").json()["paths"]["/admin/uploads"]["post"]
    assert schema["requestBody"]["content"]["multipart/form-data"]["schema"][
        "required"
    ] == ["files"]
    response = client.post(
        "/admin/uploads",
        files=[("files", ("a.txt", b"hello")), ("files", ("b.md", b""))],
    )
    assert response.status_code == 200, response.text
    returned = response.json()
    assert [(row["name"], row["size"]) for row in returned] == [
        ("a.txt", 5),
        ("b.md", 0),
    ]
    assert all(row["id"] > 0 and row["path"] and row["user_id"] for row in returned)
    with Session(engine) as session:
        rows = list(session.exec(select(Upload).order_by(Upload.id)))
        assert [
            (row.name, row.size, (root / row.path).read_bytes()) for row in rows
        ] == [
            ("a.txt", 5, b"hello"),
            ("b.md", 0, b""),
        ]


@pytest.mark.parametrize(
    "files,status",
    [
        ([("files", ("empty.txt", b""))] * 3, 400),
        ([("files", ("a.txt", b"ok")), ("files", ("b.txt", b"x" * 257))], 413),
        ([("files", ("a.txt", b"ok")), ("files", ("b.unknown", b"data"))], 400),
        ([("other", ("a.txt", b"ok"))], 422),
    ],
)
def test_rejected_batch_leaves_no_files_or_rows(batch, files, status):
    client, engine, root = batch
    assert client.post("/admin/uploads", files=files).status_code == status
    with Session(engine) as session:
        assert not session.exec(select(Upload)).first()
    assert not list(root.rglob("*"))


@pytest.mark.parametrize("known_length", [False, True])
def test_total_multipart_limit_includes_framing(batch, monkeypatch, known_length):
    client, _, root = batch
    monkeypatch.setattr(settings, "UPLOAD_MAX_REQUEST_BYTES", 256)
    headers = {"content-type": "multipart/form-data; boundary=example"}
    part = (
        b'--example\r\nContent-Disposition: form-data; name="files"; filename="a.txt"\r\n\r\n'
        + b"x" * 55
        + b"\r\n"
    )
    chunks = [part, part, b"--example--\r\n"]
    content = b"".join(chunks) if known_length else iter(chunks)
    assert (
        client.post("/admin/uploads", headers=headers, content=content).status_code
        == 413
    )
    assert not list(root.rglob("*"))


def test_storage_reads_in_chunks_and_removes_an_interrupted_copy(batch):
    _, _, root = batch

    class BoundedReads(BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 64 * 1024
            return super().read(size)

    class Interrupted(BoundedReads):
        def read(self, size=-1):
            if self.tell():
                raise OSError("fixture stream ended early")
            return super().read(size)

    name = "uploads/sample.txt"
    data = b"sample" * 15000
    upload.default_file_storage.save(name, BoundedReads(data))
    with pytest.raises(OSError, match="fixture stream ended early"):
        upload.default_file_storage.save(name, Interrupted(data))
    assert (root / name).read_bytes() == data
    assert list((root / "uploads").iterdir()) == [root / name]


def test_interrupted_final_part_releases_spools_and_discards_entire_batch(
    batch, monkeypatch
):
    import starlette.formparsers as parsers

    client, _, root = batch
    opened = []
    original = parsers.SpooledTemporaryFile

    def record(*args, **kwargs):
        spool = original(*args, **kwargs)
        opened.append(spool)
        return spool

    monkeypatch.setattr(parsers, "SpooledTemporaryFile", record)
    part = b'--example\r\nContent-Disposition: form-data; name="files"; filename="a.txt"\r\n\r\nhello\r\n'
    response = client.post(
        "/admin/uploads",
        headers={"content-type": "multipart/form-data; boundary=example"},
        content=part + part,
    )
    assert response.status_code == 400
    assert len(opened) == 2 and all(spool.closed for spool in opened)
    assert not list(root.rglob("*"))


def test_database_failure_removes_staged_batch(batch, monkeypatch):
    client, engine, root = batch

    def unavailable(session):
        raise RuntimeError("fixture database unavailable")

    monkeypatch.setattr(Session, "commit", unavailable)
    with pytest.raises(RuntimeError, match="fixture database unavailable"):
        client.post(
            "/admin/uploads",
            files=[("files", ("a.txt", b"one")), ("files", ("b.md", b"two"))],
        )
    with Session(engine) as session:
        assert not session.exec(select(Upload)).first()
    assert not any(p.is_file() for p in root.rglob("*"))


def test_authorization_precedes_multipart_parsing(batch, monkeypatch):
    from fastapi import HTTPException

    client, _, _ = batch

    def deny():
        raise HTTPException(403, "Administrator access required")

    async def unexpected_parse(parser):
        pytest.fail("multipart parser ran before authorization")

    client.app.dependency_overrides[deps.knowledge_base_operator] = deny
    monkeypatch.setattr(upload.UploadParser, "parse", unexpected_parse)
    assert (
        client.post("/admin/uploads", files={"files": ("a.txt", b"ok")}).status_code
        == 403
    )
