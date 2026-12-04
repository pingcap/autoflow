import hmac
import json
from typing import TypeVar
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import Session, select

from app.models import EmbeddingModel, LLM, RerankerModel
from app.security.model_config_view import withheld_config_revision
from app.staff_action import create_staff_action_log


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


def lock_model_defaults(session, model_type) -> dict[int, bool]:
    # Default writers read the catalog in the same order. A stale selection
    # must not clear the surviving default or create an audit event.
    return dict(
        session.exec(
            select(model_type.id, model_type.is_default)
            .order_by(model_type.id)
            .with_for_update()
        ).all()
    )


def record_model_creation(session, model, actor_id, fields):
    session.flush()
    entry = record_model_action(
        session, model, "create_model", actor_id, fields | {"is_default"}
    )
    entry.after["is_default"] = bool(model.is_default)


def record_model_action(session, model, action, actor_id, fields=()):
    # Fields come from the validated request schema. Model configuration,
    # prompts, display names, and credentials never enter this event.
    permitted_fields = {
        "name",
        "provider",
        "model",
        "config",
        "credentials",
        "top_n",
        "vector_dimension",
        "is_default",
    }
    return create_staff_action_log(
        session,
        action,
        model.__tablename__,
        model.id,
        before={},
        after={
            "actor_id": str(actor_id) if actor_id else None,
            "fields": sorted(permitted_fields.intersection(fields)),
        },
        commit=False,
    )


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
    kind = {LLM: "llm", EmbeddingModel: "embedding", RerankerModel: "reranker"}[
        model_type
    ]
    revision = withheld_config_revision(kind, current.provider, current.id, original)
    if "expected_config_revision" in changes:
        expected_revision = changes.pop("expected_config_revision")
        if (
            not revision
            or not expected_revision
            or not expected_revision.isascii()
            or not hmac.compare_digest(revision, expected_revision)
            or "expected_config" in changes
        ):
            raise HTTPException(
                409, "Model configuration changed. Reload before saving."
            )
    elif revision and ("config" in changes or "expected_config" in changes):
        raise HTTPException(
            409, "Reload the model before replacing its private configuration."
        )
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
                400, "Supply new credentials when changing provider connection settings"
            )

    changed_fields = {
        field for field, value in changes.items() if getattr(current, field) != value
    }
    for field, value in changes.items():
        setattr(current, field, value)
        flag_modified(current, field)
    if connection_changed or "credentials" in changes:
        create_staff_action_log(
            session,
            "update_provider_connection",
            current.__tablename__,
            current.id,
            before={"origins": audit_origins(original)},
            after={
                "origins": audit_origins(proposed),
                "actor_id": str(actor_id),
                "connection_changed": connection_changed,
                "credentials_submitted": "credentials" in changes,
                "fields": sorted(changed_fields),
            },
            commit=False,
        )
    elif changed_fields:
        record_model_action(session, current, "update_model", actor_id, changed_fields)
    session.commit()
    session.refresh(current)
    return current
