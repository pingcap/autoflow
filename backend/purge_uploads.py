"""Remove explicitly selected, unreferenced uploads during offline maintenance."""

import click
from pydantic import ValidationError
from sqlalchemy.orm import lazyload
from sqlmodel import Session, select

from app.core.db import engine
from app.file_storage import default_file_storage
from app.models import DataSource, DataSourceType, Document, Upload
from app.rag.datasource.file import file_config
from app.models.upload import UploadErasure


def check_references(session, targets):
    blocked = {}
    configs = select(DataSource.config).where(
        DataSource.data_source_type == DataSourceType.FILE
    )
    # Existing releases store upload IDs in JSON. A retired source can still
    # have pending work until its purge actually removes the source row.
    for config in session.exec(configs.execution_options(yield_per=128)):
        try:
            entries = file_config.validate_python(config)
        except ValidationError:
            raise click.ClickException(
                "A file source has unreadable references."
            ) from None
        for entry in entries:
            if entry.file_id in targets:
                blocked[entry.file_id] = "referenced by a data source"

    for identifier, (owner_id, path) in targets.items():
        parts = path.split("/")
        if (
            not owner_id
            or len(parts) != 3
            or parts[:2] != ["uploads", owner_id.hex]
            or parts[-1] in {"", ".", ".."}
        ):
            blocked[identifier] = "unrecognized storage location"
        elif (
            session.exec(
                select(Document.id).where(Document.source_uri == path).limit(1)
            ).first()
            is not None
        ):
            blocked[identifier] = "referenced by a document"
        elif (
            session.exec(
                select(Upload.id)
                .where(Upload.id != identifier, Upload.path == path)
                .limit(1)
            ).first()
            is not None
        ):
            blocked[identifier] = "storage path has multiple owners"
        elif (
            session.exec(
                select(UploadErasure.upload_id)
                .where(
                    UploadErasure.upload_id != identifier, UploadErasure.path == path
                )
                .limit(1)
            ).first()
            is not None
        ):
            blocked[identifier] = "storage path has another pending unlink"
    return blocked


def purge(session, storage, ids, apply):
    ids = sorted(set(ids))
    query = (
        select(Upload)
        .options(lazyload(Upload.user))
        .where(Upload.id.in_(ids))
        .order_by(Upload.id)
    )
    if apply:
        query = query.with_for_update()
    uploads = session.exec(query).all()
    active = {upload.id: upload for upload in uploads}
    journal_query = (
        select(UploadErasure)
        .where(UploadErasure.upload_id.in_(ids))
        .order_by(UploadErasure.upload_id)
    )
    if apply:
        journal_query = journal_query.with_for_update()
    journal = {row.upload_id: row for row in session.exec(journal_query)}
    targets = {row.id: (row.user_id, row.path) for row in uploads}
    for identifier, row in journal.items():
        if row.path is not None:
            if identifier in active:
                raise click.ClickException(
                    f"Upload {identifier} has an unfinished erasure and a live record."
                )
            targets[identifier] = (row.owner_id, row.path)
    blocked = check_references(session, targets) if targets else {}
    for identifier, (_, path) in targets.items():
        if identifier not in blocked:
            try:
                storage.check_upload_for_erasure(path)
            except (OSError, ValueError):
                blocked[identifier] = "storage location requires review"
    for identifier in ids:
        state = "no record"
        if identifier in targets:
            state = "eligible" if identifier in active else "file unlink pending"
        click.echo(f"{identifier}  {blocked.get(identifier, state)}")
    if not apply:
        return
    if blocked:
        raise click.ClickException(
            "Requested uploads include references or unrecognized storage."
        )

    # Persist the unlink path before touching storage. If a filesystem write or
    # process fails, the next invocation can resume even after the file is gone.
    for upload in uploads:
        row = journal.get(upload.id)
        if row is None:
            row = UploadErasure(upload_id=upload.id, owner_id=upload.user_id)
        row.owner_id = upload.user_id
        row.path = upload.path
        session.add(row)
        session.delete(upload)
    session.commit()
    for identifier in ids:
        row = session.get(UploadErasure, identifier, with_for_update=True)
        if row is not None:
            if row.path is not None:
                storage.delete(row.path)
            session.delete(row)
        session.commit()
    click.echo(f"Purged {len(targets)} upload records and files.")


@click.command()
@click.argument("upload_ids", type=click.IntRange(min=1), nargs=-1)
@click.option(
    "--queued", is_flag=True, help="Report up to 100 retired-source candidates."
)
@click.option(
    "--after-id",
    type=click.IntRange(min=0),
    default=0,
    help="Start a queued report after this ID.",
)
@click.option(
    "--apply",
    is_flag=True,
    help="Erase explicitly selected uploads during a write outage.",
)
def main(upload_ids, queued, after_id, apply):
    """Inspect upload IDs or queued candidates. The default is a read-only report."""
    if queued and (upload_ids or apply):
        raise click.UsageError(
            "Use --queued alone or with --after-id to report candidates."
        )
    if not queued and (not 1 <= len(upload_ids) <= 100 or after_id):
        raise click.UsageError("Select one to 100 upload IDs or use --queued.")
    # A lock wait can outlive the default TiDB repeatable-read snapshot.
    # Observe commits from writers whose upload row locks we just acquired.
    bind = engine
    if apply and engine.dialect.name in {"mysql", "mariadb"}:
        bind = engine.execution_options(isolation_level="READ COMMITTED")
    with Session(bind) as session:
        if queued:
            upload_ids = session.exec(
                select(UploadErasure.upload_id)
                .where(UploadErasure.upload_id > after_id)
                .order_by(UploadErasure.upload_id)
                .limit(100)
            ).all()
        if upload_ids:
            purge(session, default_file_storage, upload_ids, apply)


if __name__ == "__main__":
    main()
