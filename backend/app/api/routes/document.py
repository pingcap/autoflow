import os
from functools import partial
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import and_, func, or_
from sqlmodel import select

from app.api.deps import OptionalUserDep, SessionDep
from app.rag.chat.public_options import sources_visible
from app.security.audit import data_read
from app.file_storage import get_file_storage
from app.models import (
    Chat,
    ChatEngine,
    ChatMessage,
    ChatVisibility,
    DataSource,
    DataSourceType,
    Document,
    Upload,
)

router = APIRouter()


class UploadResponse(StreamingResponse):
    def __init__(self, file, mime_type, filename):
        self.file = file
        super().__init__(
            iter(partial(file.read, 64 * 1024), b""),
            media_type=mime_type,
            headers={
                "Content-Length": str(os.fstat(file.fileno()).st_size),
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename, safe='')}",
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "private, no-store",
            },
        )

    async def __call__(self, scope, receive, send):
        with self.file:
            await super().__call__(scope, receive, send)


@router.get("/documents/{doc_id}/download")
@data_read
def download_file(
    request: Request,
    doc_id: int,
    session: SessionDep,
    user: OptionalUserDep,
    chat_id: UUID | None = None,
):
    missing = HTTPException(status_code=404, detail="File not found")
    query = (
        select(Upload.path, Upload.name, Upload.mime_type)
        .select_from(Document)
        .join(DataSource, DataSource.id == Document.data_source_id)
        .join(
            Upload,
            (Upload.path == Document.source_uri)
            & (Upload.user_id == DataSource.user_id),
        )
        .where(
            Document.id == doc_id,
            DataSource.data_source_type == DataSourceType.FILE,
            DataSource.deleted_at.is_(None),
        )
    )
    verified = user is not None and user.is_active and user.is_verified
    if not (verified and user.is_superuser):
        if chat_id is None:
            raise missing
        visible = Chat.visibility == ChatVisibility.PUBLIC
        if verified:
            visible = or_(visible, Chat.user_id == user.id)
        # Same guest rule as app.auth.chat_access.can_continue_chat: only an
        # h2 guest-session fingerprint (never a published legacy browser ID)
        # reaches that session's private guest chats.
        browser_id = getattr(request.state, "browser_id", None)
        if browser_id and str(browser_id).startswith("h2."):
            visible = or_(
                visible,
                and_(Chat.user_id.is_(None), Chat.browser_id == browser_id),
            )
        query = (
            query.add_columns(Chat.engine_options, ChatEngine.engine_options)
            .join(Chat, Chat.id == chat_id)
            .join(ChatEngine, ChatEngine.id == Chat.engine_id)
            .where(
                visible,
                Chat.deleted_at.is_(None),
                ChatEngine.deleted_at.is_(None),
                ChatEngine.is_public.is_(True),
            )
        )
        # Bind the citation to the current upload as well as the document ID.
        citation = (
            select(ChatMessage.id)
            .where(
                ChatMessage.chat_id == Chat.id,
                ChatMessage.role == "assistant",
                func.json_contains(
                    ChatMessage.sources,
                    func.json_object("id", Document.id, "source_uri", Upload.path),
                ),
            )
            .correlate(Document, Upload, Chat)
        )
        query = query.where(citation.exists())

    upload = session.exec(query.limit(1)).first()
    if upload is None or not all(sources_visible(options) for options in upload[3:]):
        raise missing
    try:
        file = get_file_storage().open_upload(upload.path)
    except (FileNotFoundError, NotADirectoryError, ValueError):
        raise missing from None
    try:
        return UploadResponse(file, upload.mime_type, upload.name)
    except BaseException:
        file.close()
        raise
