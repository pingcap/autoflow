from typing import Annotated

from pydantic import Field

# Limits for caller-supplied retrieval requests.
GraphQuery = Annotated[str, Field(min_length=1, max_length=8192)]
GraphDepth = Annotated[int, Field(ge=0, le=3)]
GraphResultCount = Annotated[int, Field(ge=1, le=100)]
OversamplingFactor = Annotated[int, Field(ge=1, le=10)]
