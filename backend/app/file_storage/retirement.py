from pydantic import ValidationError
from sqlmodel import select

from app.models.upload import Upload, UploadErasure
from app.rag.datasource.file import file_config


def queue_source_uploads(session, sources):
    owners = {}
    for owner_id, config in sources:
        if owner_id is None:
            continue
        try:
            files = file_config.validate_python(config)
        except ValidationError:
            # An unrecognized legacy reference cannot authorize erasing a file.
            continue
        for entry in files:
            owners.setdefault(entry.file_id, set()).add(owner_id)
    if not owners:
        return
    rows = session.exec(
        select(Upload.id, Upload.user_id)
        .where(Upload.id.in_(owners))
        .order_by(Upload.id)
        .with_for_update()
    ).all()
    for upload_id, owner_id in rows:
        if owner_id in owners[upload_id]:
            queue_upload(session, upload_id, owner_id)


def queue_upload(session, upload_id, owner_id):
    """Record the candidate while its owner holds the upload row lock."""
    if session.get(UploadErasure, upload_id, with_for_update=True) is None:
        session.add(UploadErasure(upload_id=upload_id, owner_id=owner_id))
