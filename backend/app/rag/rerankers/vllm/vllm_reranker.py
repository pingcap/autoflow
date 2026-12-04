from math import isfinite
from typing import List, Optional

from app.core.config import settings
from app.security.service_http import post_service_json

from llama_index.core.bridge.pydantic import Field
from llama_index.core.callbacks import CBEventType, EventPayload
from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.events.rerank import (
    ReRankEndEvent,
    ReRankStartEvent,
)
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle

dispatcher = get_dispatcher(__name__)


class VLLMRerank(BaseNodePostprocessor):
    base_url: str = Field(default="", description="The base URL of vLLM API.")
    model: str = Field(default="", description="The model to use when calling API.")

    top_n: int = Field(description="Top N nodes to return.")

    def __init__(
        self,
        top_n: int = 2,
        model: str = "BAAI/bge-reranker-v2-m3",
        base_url: str = "http://localhost:8000",
    ):
        super().__init__(top_n=top_n, model=model)
        self.base_url = base_url
        self.model = model

    @classmethod
    def class_name(cls) -> str:
        return "VLLMRerank"

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        dispatcher.event(
            ReRankStartEvent(
                query=query_bundle,
                nodes=nodes,
                top_n=self.top_n,
                model_name=self.model,
            )
        )

        if query_bundle is None:
            raise ValueError("Missing query bundle in extra info.")
        if len(nodes) == 0:
            return []

        with self.callback_manager.event(
            CBEventType.RERANKING,
            payload={
                EventPayload.NODES: nodes,
                EventPayload.MODEL_NAME: self.model,
                EventPayload.QUERY_STR: query_bundle.query_str,
                EventPayload.TOP_K: self.top_n,
            },
        ) as event:
            texts = [
                node.node.get_content(metadata_mode=MetadataMode.EMBED)
                for node in nodes
            ]
            response = post_service_json(
                f"{self.base_url.rstrip('/')}/v1/score",
                {
                    "text_1": query_bundle.query_str,
                    "model": self.model,
                    "text_2": texts,
                },
                allowed_origins=settings.RERANKER_ALLOWED_ORIGINS,
                local_http=True,
                seconds=60,
            )
            rows = response.get("data")
            if not isinstance(rows, list) or len(rows) != len(nodes):
                raise RuntimeError("Unexpected vLLM reranking response")
            scores = [
                row.get("score") if isinstance(row, dict) else None for row in rows
            ]
            if not all(
                type(score) in (int, float) and isfinite(score) for score in scores
            ):
                raise RuntimeError("Invalid vLLM reranking scores")
            results = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[
                : self.top_n
            ]

            new_nodes = []
            for result in results:
                new_node_with_score = NodeWithScore(
                    node=nodes[result[0]].node, score=result[1]
                )
                new_nodes.append(new_node_with_score)
            event.on_end(payload={EventPayload.NODES: new_nodes})

        dispatcher.event(ReRankEndEvent(nodes=new_nodes))
        return new_nodes
