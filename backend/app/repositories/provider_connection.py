import json
from typing import TypeVar
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import Session, select

from app.models import EmbeddingModel, LLM, RerankerModel
from app.security.audit import make_audit_record
from app.security.provider_config import (
    prepare_provider_config,
    ProviderConfigurationError,
)


ProviderModel = TypeVar("ProviderModel", LLM, EmbeddingModel, RerankerModel)
# Only scalar inference settings can change independently. SDK-specific options,
# including nested settings and options introduced by future SDKs, stay bound.
TUNING_FIELDS = {
    "context_window",
    "dimensions",
    "embed_batch_size",
    "frequency_penalty",
    "is_chat_model",
    "is_function_calling_model",
    "max_retries",
    "max_tokens",
    "num_workers",
    "presence_penalty",
    "request_timeout",
    "seed",
    "system_prompt",
    "temperature",
    "timeout",
    "top_k",
    "top_p",
}


def connection_settings(config):
    if config is None:
        return {}
    if not isinstance(config, dict):
        return config
    return {
        k: v
        for k, v in config.items()
        if k not in TUNING_FIELDS or isinstance(v, (list, dict))
    }


def audit_origins(config):
    origins = {}
    if isinstance(config, dict):
        for key in ("api_base", "base_url", "api_url", "azure_endpoint"):
            value = config.get(key)
            if not isinstance(value, str):
                continue
            try:
                url = urlsplit(value)
                host = url.hostname
                if url.scheme in {"http", "https"} and host:
                    host = f"[{host}]" if ":" in host else host
                    port = f":{url.port}" if url.port is not None else ""
                    origins[key] = f"{url.scheme}://{host}{port}"
            except ValueError:
                continue
    return origins


def update_provider_model(
    session: Session, model: ProviderModel, update: BaseModel, actor_id: UUID
) -> ProviderModel:
    model_type = type(model)
    statement = (
        select(model_type)
        .where(model_type.id == model.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    current = session.exec(statement).one_or_none()
    if current is None:
        raise HTTPException(404, "Model connection no longer exists")

    changes = update.model_dump(exclude_unset=True)
    original = current.config
    if "expected_config" in changes:
        expected = changes.pop("expected_config")
        if json.dumps(expected, sort_keys=True) != json.dumps(original, sort_keys=True):
            raise HTTPException(
                409, "Model configuration changed. Reload before saving."
            )
    proposed = changes.get("config", original)
    connection_changed = "config" in changes and (
        json.dumps(connection_settings(original), sort_keys=True)
        != json.dumps(connection_settings(proposed), sort_keys=True)
    )
    if connection_changed:
        replacement = changes.get("credentials")
        keyless = current.provider in {"ollama", "local", "vllm", "xinference"}
        uses_dictionary = current.provider in {
            "bedrock",
            "vertex_ai",
            "anthropic_vertex",
        }
        if uses_dictionary:
            supplied = isinstance(replacement, dict) and bool(replacement)
        else:
            supplied = isinstance(replacement, str) and bool(replacement.strip())
        if not supplied and not (keyless and not current.credentials):
            raise HTTPException(
                400, "Changing provider connection settings requires fresh credentials"
            )

    kind = {LLM: "llm", EmbeddingModel: "embedding", RerankerModel: "reranker"}[
        model_type
    ]
    try:
        validated = prepare_provider_config(
            kind,
            current.provider,
            current.model,
            proposed,
            changes.get("credentials", current.credentials),
        )
    except ProviderConfigurationError as error:
        raise HTTPException(400, str(error)) from None
    if "config" in changes:
        changes["config"] = validated

    for field, value in changes.items():
        setattr(current, field, value)
        flag_modified(current, field)
    if connection_changed or "credentials" in changes:
        fields = []
        if connection_changed:
            fields.append("config")
        if "credentials" in changes:
            fields.append("credentials")
        record = make_audit_record(
            "update_provider_connection", current.__tablename__, current.id, fields
        )
        record.actor_id = str(actor_id)
        # Keep the general audit trail free of configuration values. Dedicated
        # connection events carry only canonical origins for operator review.
        record.before = {"origins": audit_origins(original)}
        record.after = {"origins": audit_origins(changes.get("config", original))}
        session.add(record)
    session.commit()
    session.refresh(current)
    return current
