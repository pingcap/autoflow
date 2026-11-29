import json


def public_engine_options(options: dict | str) -> dict:
    """Project current configuration and saved chat snapshots onto public fields."""
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except ValueError:
            options = None
    if not isinstance(options, dict):
        return {"hide_sources": True, "is_external_engine": False}

    fields = (
        "knowledge_base",
        "knowledge_graph",
        "vector_search",
        "refine_question_with_kg",
        "clarify_question",
        "further_questions",
        "hide_sources",
    )
    public = {name: options[name] for name in fields if name in options}
    if "llm" in options:
        # The stored LLM options are private prompt templates.
        public["llm"] = {}
    service = options.get("external_engine_config")
    if isinstance(service, dict):
        public["is_external_engine"] = bool(service.get("stream_chat_api_url"))
    else:
        public["is_external_engine"] = options.get("is_external_engine") is True
    return public
