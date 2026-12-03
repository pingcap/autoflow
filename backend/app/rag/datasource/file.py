import docx
import pptx
import openpyxl
from pydantic import BaseModel, Field, TypeAdapter
from sqlmodel import Session, select
from sqlalchemy.orm import lazyload
from uuid import UUID
from typing import Generator, IO
from pypdf import PdfReader

from app.models import Document, Upload
from app.file_storage import default_file_storage
from app.types import MimeTypes
from .base import BaseDataSource


class FileConfig(BaseModel):
    file_id: int = Field(gt=0)
    file_name: str | None = None


file_config = TypeAdapter(list[FileConfig])


class FileUploadUnavailable(ValueError):
    def __init__(self):
        super().__init__("One or more uploads are unavailable")


def require_owned_uploads(
    session: Session,
    owner_id: UUID | None,
    files: list[FileConfig],
    *,
    lock: bool = False,
) -> None:
    if owner_id is None:
        raise FileUploadUnavailable()
    ids = {entry.file_id for entry in files}
    if not ids:
        return
    query = (
        select(Upload.id)
        .where(Upload.user_id == owner_id, Upload.id.in_(ids))
        .order_by(Upload.id)
    )
    if lock:
        query = query.with_for_update()
    found = session.exec(query)
    if set(found) != ids:
        raise FileUploadUnavailable()


class FileDataSource(BaseDataSource):
    def validate_config(self):
        self.files = file_config.validate_python(self.config)

    def load_documents(self) -> Generator[Document, None, None]:
        require_owned_uploads(self.session, self.user_id, self.files)
        for entry in self.files:
            upload = self.session.exec(
                select(Upload)
                .options(lazyload(Upload.user))
                .where(Upload.id == entry.file_id, Upload.user_id == self.user_id)
            ).one_or_none()
            if upload is None:
                raise FileUploadUnavailable()

            with default_file_storage.open_upload(upload.path) as f:
                if upload.mime_type == MimeTypes.PDF:
                    content = extract_text_from_pdf(f)
                    mime_type = MimeTypes.PLAIN_TXT
                elif upload.mime_type == MimeTypes.DOCX:
                    content = extract_text_from_docx(f)
                    mime_type = MimeTypes.PLAIN_TXT
                elif upload.mime_type == MimeTypes.PPTX:
                    content = extract_text_from_pptx(f)
                    mime_type = MimeTypes.PLAIN_TXT
                elif upload.mime_type == MimeTypes.XLSX:
                    content = extract_text_from_xlsx(f)
                    mime_type = MimeTypes.PLAIN_TXT
                elif upload.mime_type == MimeTypes.MARKDOWN:
                    content = f.read()
                    mime_type = MimeTypes.MARKDOWN
                else:
                    content = f.read()
                    mime_type = upload.mime_type

            document = Document(
                name=upload.name,
                hash=hash(content),
                content=content,
                mime_type=mime_type,
                knowledge_base_id=self.knowledge_base_id,
                data_source_id=self.data_source_id,
                source_uri=upload.path,
                last_modified_at=upload.created_at,
            )
            yield document


def extract_text_from_pdf(file: IO) -> str:
    reader = PdfReader(file)
    return "\n\n".join([page.extract_text() for page in reader.pages])


def extract_text_from_docx(file: IO) -> str:
    document = docx.Document(file)
    full_text = []
    for paragraph in document.paragraphs:
        full_text.append(paragraph.text)
    return "\n\n".join(full_text)


def extract_text_from_pptx(file: IO) -> str:
    presentation = pptx.Presentation(file)
    full_text = []
    for slide in presentation.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                full_text.append(shape.text)
    return "\n\n".join(full_text)


def extract_text_from_xlsx(file: IO) -> str:
    wb = openpyxl.load_workbook(file)
    full_text = []
    for sheet in wb.worksheets:
        full_text.append(f"Sheet: {sheet.title}")
        sheet_string = "\n".join(
            ",".join(map(str, row)) for row in sheet.iter_rows(values_only=True)
        )
        full_text.append(sheet_string)
    return "\n\n".join(full_text)
