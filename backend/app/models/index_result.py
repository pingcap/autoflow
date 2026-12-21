from enum import StrEnum
from typing import Annotated
from uuid import UUID

import httpx
from pydantic import PlainSerializer
from sqlalchemy.exc import SQLAlchemyError


class IndexFailure(StrEnum):
    TIMEOUT = "Indexing timed out. Retry the indexing task."
    CONNECTION = "Indexing could not reach a dependency. Check connectivity and retry."
    STORAGE = "Indexing could not save its results. Check database health and retry."
    EMPTY_DOCUMENT = (
        "No text could be extracted. For scanned PDFs, run OCR before uploading again."
    )
    INPUT = "Indexing could not use the input or configuration. Check both and retry."
    UNKNOWN = "Indexing failed. Check the indexing configuration and retry."


def index_failure(error: Exception) -> IndexFailure:
    if isinstance(error, (TimeoutError, httpx.TimeoutException)):
        return IndexFailure.TIMEOUT
    if isinstance(error, (ConnectionError, httpx.ConnectError)):
        return IndexFailure.CONNECTION
    if isinstance(error, SQLAlchemyError):
        return IndexFailure.STORAGE
    if isinstance(error, ValueError):
        return IndexFailure.INPUT
    return IndexFailure.UNKNOWN


IN_PROGRESS = "Indexing in progress."
_PUBLIC_RESULTS = frozenset(result.value for result in IndexFailure) | {IN_PROGRESS}


def public_index_result(value: str | None) -> str | None:
    if value is None:
        return None
    if value in _PUBLIC_RESULTS:
        return value
    # Running attempts contain an internal UUID. Previous workers stored free-form
    # provider and database tracebacks in this same column.
    if value.startswith("Indexing document (") and value.endswith(")"):
        try:
            UUID(value[len("Indexing document (") : -1])
        except ValueError:
            pass
        else:
            return IN_PROGRESS
    return IndexFailure.UNKNOWN.value


PublicIndexResult = Annotated[str | None, PlainSerializer(public_index_result)]
