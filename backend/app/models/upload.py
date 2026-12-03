from uuid import UUID
from typing import Optional

from sqlmodel import (
    SQLModel,
    Field,
    Column,
    String,
    Relationship as SQLRelationship,
)

from app.models.base import UpdatableBaseModel
from app.types import MimeTypes


class Upload(UpdatableBaseModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(max_length=255)
    size: int = Field(default=0)
    path: str = Field(max_length=255)
    mime_type: MimeTypes = Field(sa_column=Column(String(128), nullable=False))
    user_id: UUID = Field(foreign_key="users.id", nullable=True)
    user: "User" = SQLRelationship(  # noqa:F821
        sa_relationship_kwargs={
            "lazy": "joined",
            "primaryjoin": "Upload.user_id == User.id",
        },
    )

    __tablename__ = "uploads"


class UploadErasure(SQLModel, table=True):
    """A retired source's candidate, or a committed file unlink awaiting retry."""

    __tablename__ = "upload_erasures"
    upload_id: int = Field(primary_key=True, sa_column_kwargs={"autoincrement": False})
    owner_id: UUID
    path: str | None = Field(default=None, max_length=255)
