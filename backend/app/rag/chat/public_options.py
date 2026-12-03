import json

from pydantic import TypeAdapter
from typing_extensions import TypedDict


class _LinkedBase(TypedDict):
    id: int


class _KnowledgeBase(TypedDict, total=False):
    linked_knowledge_base: _LinkedBase | None
    linked_knowledge_bases: list[_LinkedBase] | None


class _KnowledgeGraph(TypedDict, total=False):
    enabled: bool
    using_intent_search: bool
    depth: int
    include_meta: bool
    with_degree: bool


class _Reranker(TypedDict, total=False):
    enabled: bool
    model_id: int | None
    top_n: int


class _VectorSearch(TypedDict, total=False):
    top_k: int
    similarity_top_k: int | None
    oversampling_factor: int | None
    reranker: _Reranker | None


class _ReaderOptions(TypedDict, total=False):
    knowledge_base: _KnowledgeBase | None
    knowledge_graph: _KnowledgeGraph | None
    vector_search: _VectorSearch | None
    refine_question_with_kg: bool
    clarify_question: bool
    further_questions: bool
    hide_sources: bool


_reader_options = TypeAdapter(_ReaderOptions)


def public_engine_options(options: dict | str) -> dict:
    """Project current configuration and saved chat snapshots onto public fields."""
    try:
        if isinstance(options, str):
            options = json.loads(options)
        # Validate raw historical snapshots too. Nested metadata filters and any
        # fields added to operator configuration stay out of reader responses.
        public = dict(_reader_options.validate_python(options))
    except (ValueError, RecursionError):
        return {"hide_sources": True, "is_external_engine": False}

    if "llm" in options:
        # The stored LLM options are private prompt templates.
        public["llm"] = {}
    service = options.get("external_engine_config")
    if isinstance(service, dict):
        public["is_external_engine"] = bool(service.get("stream_chat_api_url"))
    else:
        public["is_external_engine"] = options.get("is_external_engine") is True
    return public
