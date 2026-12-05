"""Client for the local embedding service."""

from typing import Any, List, Optional
from app.rag.local_model_http import (
    apost_local_model,
    batch_results,
    local_model_batches,
    local_model_endpoint,
    post_local_model,
)

from llama_index.core.base.embeddings.base import DEFAULT_EMBED_BATCH_SIZE
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.callbacks.base import CallbackManager
from llama_index.core.embeddings import BaseEmbedding

MAX_BATCH_SIZE = 500


class _APICaller:
    def __init__(
        self,
        model: str,
        api_url: str,
        api_key: str | None = None,
        normalize_embeddings: bool = True,
        **kwargs: Any,
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.normalize_embeddings = normalize_embeddings

    def payload(self, sentences: list[str]) -> dict:
        return {
            "sentences": sentences,
            "model": self.model,
            "normalize_embeddings": self.normalize_embeddings,
        }

    def get_embeddings(self, sentences: list[str]) -> List[List[float]]:
        embeddings = []
        for batch in local_model_batches(self.api_url, "embedding", sentences):
            response = post_local_model(
                self.api_url, "embedding", self.payload(batch), api_key=self.api_key
            )
            embeddings.extend(batch_results(response, "embeddings", len(batch)))
        return embeddings

    async def aget_embeddings(self, sentences: list[str]) -> List[List[float]]:
        embeddings = []
        for batch in local_model_batches(self.api_url, "embedding", sentences):
            response = await apost_local_model(
                self.api_url, "embedding", self.payload(batch), api_key=self.api_key
            )
            embeddings.extend(batch_results(response, "embeddings", len(batch)))
        return embeddings


class LocalEmbedding(BaseEmbedding):
    model: str = Field(
        default="BAAI/bge-m3",
        description="The model to use for local embeddings",
    )

    _encoding_queries: str = PrivateAttr()
    _encoding_documents: str = PrivateAttr()
    _api: Any = PrivateAttr()

    def __init__(
        self,
        model: str = "BAAI/bge-m3",
        api_url: str | None = None,
        api_key: str | None = None,
        normalize_embeddings: bool = True,
        embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        callback_manager: Optional[CallbackManager] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            embed_batch_size=embed_batch_size,
            callback_manager=callback_manager,
            model=model,
            **kwargs,
        )
        self._api: _APICaller = _APICaller(
            model=model,
            api_url=api_url or local_model_endpoint("embedding"),
            api_key=api_key,
            normalize_embeddings=normalize_embeddings,
        )

    @classmethod
    def class_name(cls) -> str:
        return "LocalEmbedding"

    def _get_query_embedding(self, query: str) -> List[float]:
        """Get query embedding."""
        return self._api.get_embeddings([query])[0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        """The asynchronous version of _get_query_embedding."""
        result = await self._api.aget_embeddings([query])
        return result[0]

    def _get_text_embedding(self, text: str) -> List[float]:
        """Get text embedding."""
        return self._get_text_embeddings([text])[0]

    async def _aget_text_embedding(self, text: str) -> List[float]:
        """Asynchronously get text embedding."""
        result = await self._aget_text_embeddings([text])
        return result[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._api.get_embeddings(texts)

    async def _aget_text_embeddings(
        self,
        texts: List[str],
    ) -> List[List[float]]:
        return await self._api.aget_embeddings(texts)
