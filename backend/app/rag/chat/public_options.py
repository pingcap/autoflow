"""Project stored options to the features used by public chat clients."""

import json

from pydantic import TypeAdapter, ValidationError


_BOOLEAN = TypeAdapter(bool)


def _options(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    return value if isinstance(value, dict) else None


def sources_visible(value) -> bool:
    options = _options(value)
    if options is None:
        return False
    try:
        return not _BOOLEAN.validate_python(options.get("hide_sources", False))
    except ValidationError:
        return False


def public_engine_options(value, *, hide_sources: bool = False) -> dict:
    options = _options(value)
    if options is None:
        return {"hide_sources": True, "is_external_engine": False}
    hidden = hide_sources or not sources_visible(options)
    external = options.get("external_engine_config")
    public = {
        "hide_sources": hidden,
        "is_external_engine": (
            bool(external.get("stream_chat_api_url"))
            if isinstance(external, dict)
            else options.get("is_external_engine") is True
        ),
    }
    for key in ("refine_question_with_kg", "clarify_question", "further_questions"):
        if isinstance(options.get(key), bool):
            public[key] = options[key]
    graph = options.get("knowledge_graph")
    if isinstance(graph, dict):
        public["knowledge_graph"] = {
            "enabled": graph.get("enabled", True) is True and not hidden
        }
    if "llm" in options:
        public["llm"] = {}
    return public


def chat_sources_visible(chat) -> bool:
    # A detached model must not lazy-load an engine during response serialization.
    engine = vars(chat).get("engine")
    return bool(
        engine
        and sources_visible(chat.engine_options)
        and sources_visible(engine.engine_options)
    )
