import os
import time
from contextlib import ExitStack
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from app.api.deps import SessionDep, KnowledgeBaseOperatorDep
from app.core.config import settings
from app.file_storage import default_file_storage
from app.utils.uuid6 import uuid7
from app.models import Upload
from app.types import MimeTypes
from app.site_settings import SiteSetting

router = APIRouter()

SUPPORTED_FILE_TYPES = {
    ".txt": MimeTypes.PLAIN_TXT,
    ".md": MimeTypes.MARKDOWN,
    ".pdf": MimeTypes.PDF,
    ".docx": MimeTypes.DOCX,
    ".pptx": MimeTypes.PPTX,
    ".xlsx": MimeTypes.XLSX,
    ".csv": MimeTypes.CSV,
}


class UploadReceipt(BaseModel):
    id: int
    name: str
    size: int
    mime_type: MimeTypes


class UploadTooLarge(MultiPartException):
    pass


class UploadParser(MultiPartParser):
    complete = False

    def on_end(self):
        self.complete = True


async def upload_parts(request: Request):
    limit = settings.UPLOAD_MAX_REQUEST_BYTES
    if (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "multipart/form-data"
    ):
        raise HTTPException(422, "Expected multipart file uploads")
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal() or len(length) > 20:
            raise HTTPException(400, "Invalid Content-Length")
        if int(length) > limit:
            raise HTTPException(413, "Upload request exceeds the size limit")

    async def bounded_stream():
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                raise UploadTooLarge("Upload request exceeds the size limit")
            yield chunk

    parser = UploadParser(
        request.headers,
        bounded_stream(),
        max_files=settings.UPLOAD_MAX_FILES,
        max_fields=0,
    )
    form = None
    try:
        try:
            form = await parser.parse()
        except UploadTooLarge as exc:
            raise HTTPException(413, exc.message) from exc
        except (MultiPartException, MultipartParseError) as exc:
            raise HTTPException(
                400, "Invalid multipart upload or too many parts"
            ) from exc
        if not parser.complete:
            raise HTTPException(400, "Incomplete multipart upload")
        files = form.getlist("files")
        if not files or any(
            name != "files" or not isinstance(value, UploadFile)
            for name, value in form.multi_items()
        ):
            raise HTTPException(422, "Expected file parts named files")
        yield files
    finally:
        if form is not None:
            await form.close()
        # Older Starlette versions only clean up on MultiPartException. A
        # disconnect or incomplete final part can leave a spool outside FormData.
        for spool in parser._files_to_close_on_error:
            if not spool.closed:
                spool.close()


@router.post(
    "/admin/uploads",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["files"],
                        "properties": {
                            "files": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"},
                            }
                        },
                    }
                }
            },
        }
    },
)
def upload_files(
    session: SessionDep,
    user: KnowledgeBaseOperatorDep,
    files: Annotated[list[UploadFile], Depends(upload_parts)],
) -> list[Upload] | list[UploadReceipt]:
    uploads = []
    max_size = SiteSetting.max_upload_file_size
    for file in files:
        if not file.filename:
            raise HTTPException(400, "File name cannot be empty")
        if file.size is None or file.size > max_size:
            raise HTTPException(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                "File exceeds the configured upload size limit",
            )
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in SUPPORTED_FILE_TYPES:
            raise HTTPException(
                400,
                f"File type {ext} not supported. Supported types: {SUPPORTED_FILE_TYPES.keys()}",
            )
        uploads.append(
            Upload(
                name=file.filename,
                size=file.size,
                mime_type=SUPPORTED_FILE_TYPES[ext],
                user_id=user.id,
                path=f"uploads/{user.id.hex}/{int(time.time())}-{uuid7().hex}{ext}",
            )
        )

    with ExitStack() as cleanup:
        for upload, file in zip(uploads, files):
            default_file_storage.save(upload.path, file.file)
            cleanup.callback(default_file_storage.delete, upload.path)
        session.add_all(uploads)
        session.commit()
        cleanup.pop_all()
    for upload in uploads:
        session.refresh(upload)
    if user.is_superuser:
        return uploads
    return [
        UploadReceipt.model_validate(item, from_attributes=True) for item in uploads
    ]
