from io import BytesIO
from uuid import uuid4

import click
import pytest
from click.testing import CliRunner
from sqlalchemy import text
from sqlmodel import Session, create_engine, select

import purge_uploads
from app.core.config import settings
from app.file_storage import default_file_storage as storage
from app.models import DataSource, Upload, User
from app.models.upload import UploadErasure
from app.repositories import knowledge_base_repo
from app.types import MimeTypes


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine("sqlite://")
    for model in (User, DataSource, Upload, UploadErasure):
        model.__table__.create(engine)
    with engine.begin() as conn:
        for table in ("knowledge_base_datasources", "pending_datasource_removals"):
            conn.exec_driver_sql(
                f"CREATE TABLE {table} (data_source_id INTEGER, knowledge_base_id INTEGER)"
            )
        conn.exec_driver_sql(
            "CREATE TABLE documents (id INTEGER PRIMARY KEY, source_uri TEXT, data_source_id INTEGER)"
        )
    monkeypatch.setattr(settings, "LOCAL_FILE_STORAGE_PATH", str(tmp_path))
    yield engine
    engine.dispose()


def owner(session):
    row = User(email=f"{uuid4().hex}@example.org", hashed_password="fixture")
    session.add(row)
    session.flush()
    return row.id


def upload(session, owner_id):
    path = f"uploads/{owner_id.hex}/{uuid4().hex}.txt"
    row = Upload(
        user_id=owner_id,
        name="fixture.txt",
        path=path,
        size=7,
        mime_type=MimeTypes.PLAIN_TXT,
    )
    session.add(row)
    session.flush()
    storage.save(path, BytesIO(b"fixture"))
    return row


def source(session, owner_id, ids):
    row = DataSource(
        name="fixture",
        user_id=owner_id,
        description="",
        data_source_type="file",
        config=[{"file_id": n} for n in ids],
    )
    session.add(row)
    session.flush()
    return row.id


def row_exists(session, identifier):
    return (
        session.exec(select(Upload.id).where(Upload.id == identifier)).first()
        is not None
    )


def check_source_retirement(engine):
    with Session(engine, expire_on_commit=False) as session:
        alice, bob = owner(session), owner(session)
        first, shared, unrelated = (
            upload(session, alice),
            upload(session, alice),
            upload(session, bob),
        )
        retired = source(session, alice, [first.id, shared.id, unrelated.id])
        source(session, alice, [shared.id])
        session.commit()
        knowledge_base_repo.delete_unused_datasources(session, [retired])
        session.commit()
        assert set(session.exec(select(UploadErasure.upload_id))) == {
            first.id,
            shared.id,
        }
        purge_uploads.purge(session, storage, [first.id], False)
        assert storage.exists(first.path) and row_exists(session, first.id)
        with pytest.raises(click.ClickException):
            purge_uploads.purge(session, storage, [first.id, shared.id], True)
        assert storage.exists(first.path) and row_exists(session, first.id)
        purge_uploads.purge(session, storage, [first.id], True)
        assert not storage.exists(first.path) and not row_exists(session, first.id)
        assert set(session.exec(select(UploadErasure.upload_id))) == {shared.id}
        assert storage.exists(shared.path) and storage.exists(unrelated.path)


def test_retired_sources_queue_only_owned_uploads_and_preserve_shared_content(db):
    check_source_retirement(db)


def test_document_duplicate_path_and_ambiguous_source_block_erasure(db):
    with Session(db, expire_on_commit=False) as session:
        uid = owner(session)
        first = upload(session, uid)
        duplicate = upload(session, uid)
        duplicate.path = first.path
        session.add(duplicate)
        session.commit()
        with pytest.raises(click.ClickException):
            purge_uploads.purge(session, storage, [first.id], True)
        session.delete(duplicate)
        session.execute(
            text("INSERT INTO documents (id, source_uri) VALUES (4, :path)"),
            {"path": first.path},
        )
        session.commit()
        with pytest.raises(click.ClickException):
            purge_uploads.purge(session, storage, [first.id], True)
        session.execute(text("DELETE FROM documents WHERE id=4"))
        invalid = DataSource(
            name="legacy",
            description="",
            user_id=uid,
            data_source_type="file",
            config={"unrecognized": []},
        )
        session.add(invalid)
        session.commit()
        with pytest.raises(click.ClickException, match="unreadable references"):
            purge_uploads.purge(session, storage, [first.id], True)
        assert row_exists(session, first.id) and storage.exists(first.path)


def test_erasure_recovers_after_unlink_and_before_journal_ack(db, monkeypatch):
    with Session(db, expire_on_commit=False) as session:
        item = upload(session, owner(session))
        session.commit()
        identifier, path = item.id, item.path
        remove = storage.delete

        def interrupted(name):
            remove(name)
            raise OSError("fixture interruption")

        with monkeypatch.context() as patch:
            patch.setattr(storage, "delete", interrupted)
            with pytest.raises(OSError, match="fixture interruption"):
                purge_uploads.purge(session, storage, [identifier], True)
    with Session(db) as session:
        assert not row_exists(session, identifier) and not storage.exists(path)
        assert session.get(UploadErasure, identifier).path == path
        purge_uploads.purge(session, storage, [identifier], True)
        assert session.get(UploadErasure, identifier) is None


def test_cli_dry_run_preserves_bytes_and_metadata(db, monkeypatch):
    monkeypatch.setattr(purge_uploads, "engine", db)
    with Session(db, expire_on_commit=False) as session:
        item = upload(session, owner(session))
        session.commit()
        identifier, path = item.id, item.path
    run = CliRunner()
    result = run.invoke(purge_uploads.main, [str(identifier)])
    assert (
        result.exit_code == 0 and "eligible" in result.output and storage.exists(path)
    )
    assert run.invoke(purge_uploads.main, ["--queued", "--apply"]).exit_code == 2
    assert run.invoke(purge_uploads.main, ["--apply", str(identifier)]).exit_code == 0
    assert not storage.exists(path)


def test_storage_rejects_linked_files_and_wrong_owner(db, tmp_path):
    with Session(db, expire_on_commit=False) as session:
        item = upload(session, owner(session))
        session.commit()
        original = tmp_path / item.path
        outside = tmp_path / "retained.txt"
        original.rename(outside)
        original.symlink_to(outside)
        with pytest.raises(ValueError, match="Invalid upload file"):
            storage.delete(item.path)
        with pytest.raises(click.ClickException):
            purge_uploads.purge(session, storage, [item.id], True)
        assert row_exists(session, item.id)
        assert outside.read_bytes() == b"fixture"
        item.path = f"uploads/{uuid4().hex}/fixture.txt"
        session.add(item)
        session.commit()
        with pytest.raises(click.ClickException):
            purge_uploads.purge(session, storage, [item.id], True)
        assert row_exists(session, item.id)
