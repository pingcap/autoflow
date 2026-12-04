from datetime import datetime
from typing import Any, ClassVar

from pydantic import BaseModel, field_validator
from typing_extensions import Optional
from app.rag.embeddings.provider import EmbeddingProvider
from app.security.model_config_view import PrivateConfigView


class EmbeddingModelCreate(BaseModel):
    name: str
    provider: EmbeddingProvider
    model: str
    vector_dimension: int
    config: dict | list | None
    credentials: Any
    is_default: Optional[bool] = False

    @field_validator("vector_dimension")
    def vector_dimension_must_gt_1(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(
                "The vector dimension of the Embedding model should be at least greater than 1."
            )
        return v


class EmbeddingModelUpdate(BaseModel):
    name: Optional[str] = None
    config: Optional[dict | list] = None
    expected_config: dict | list | None = None
    expected_config_revision: str | None = None
    credentials: Optional[str | dict] = None


class EmbeddingModelItem(BaseModel):
    id: int
    name: str
    provider: EmbeddingProvider
    model: str
    vector_dimension: int
    is_default: bool


class EmbeddingModelDetail(PrivateConfigView, BaseModel):
    config_kind: ClassVar[str] = "embedding"
    id: int
    name: str
    provider: EmbeddingProvider
    model: str
    vector_dimension: int
    config: dict | list | None
    is_default: bool
    created_at: datetime
    updated_at: datetime


class EmbeddingModelTestResult(BaseModel):
    success: bool
    error: str = ""
