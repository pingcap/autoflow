"""Read and replace historical SDK settings without returning private options."""

import hmac
import json
from typing import ClassVar
from urllib.parse import urlsplit

from pydantic import model_validator


# SDKs also accept transport and authentication options. Only expose settings
# with a known display shape; all other options still round-trip through storage.
ENDPOINT_FIELDS = {"api_base", "base_url", "api_url", "azure_endpoint"}
SCALAR_FIELDS = {
    "api_version",
    "azure_deployment",
    "context_window",
    "deployment_name",
    "dimensions",
    "embed_batch_size",
    "embedding_type",
    "engine",
    "input_type",
    "is_chat_model",
    "is_function_calling_model",
    "json_mode",
    "late_chunking",
    "location",
    "max_retries",
    "max_tokens",
    "mode",
    "normalize",
    "normalize_embeddings",
    "num_workers",
    "project",
    "query_instruction",
    "reasoning_effort",
    "request_timeout",
    "strict",
    "system_prompt",
    "task",
    "temperature",
    "text_instruction",
    "thinking",
    "timeout",
    "truncate",
    "truncation",
}
GENERATION_FIELDS = {
    "dimensions",
    "frequency_penalty",
    "max_completion_tokens",
    "max_output_tokens",
    "normalize",
    "num_ctx",
    "num_predict",
    "presence_penalty",
    "reasoning_effort",
    "repeat_penalty",
    "response_format",
    "seed",
    "stop",
    "top_k",
    "top_p",
}


def _displayable_endpoint(value):
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or any(c.isspace() or ord(c) < 32 for c in value)
    ):
        return False
    try:
        endpoint = urlsplit(value)
        return (
            endpoint.scheme in ("http", "https")
            and bool(endpoint.hostname)
            and endpoint.port != 0
            and endpoint.username is None
            and endpoint.password is None
            and not endpoint.query
            and not endpoint.fragment
        )
    except ValueError:
        return False


def _visible_generation_option(field, value):
    if field == "stop" and isinstance(value, list):
        return all(isinstance(item, str) for item in value)
    if field == "response_format" and isinstance(value, dict):
        return set(value) == {"type"} and value["type"] in ("text", "json_object")
    return not isinstance(value, (list, dict))


def _visible_config(config):
    if config is None or config == []:
        return True
    if not isinstance(config, dict):
        return False
    for field, value in config.items():
        if field in ENDPOINT_FIELDS:
            if not _displayable_endpoint(value):
                return False
        elif field in ("additional_kwargs", "ollama_additional_kwargs"):
            if not isinstance(value, dict) or set(value) - GENERATION_FIELDS:
                return False
            if not all(_visible_generation_option(k, v) for k, v in value.items()):
                return False
        elif field not in SCALAR_FIELDS or isinstance(value, (list, dict)):
            return False
    return True


def withheld_config_revision(kind, provider, model_id, config):
    provider = getattr(provider, "value", provider)
    if _visible_config(config):
        return None
    from app.models.base import get_aes_key

    key = hmac.digest(get_aes_key(), b"autoflow:model-config-revision:v1", "sha256")
    message = json.dumps(
        [kind, provider, model_id, config], sort_keys=True, separators=(",", ":")
    )
    return hmac.digest(key, message.encode(), "sha256").hex()


class PrivateConfigView:
    """Applied only to response models, never to stored configuration."""

    config_kind: ClassVar[str]
    withheld_config_revision: str | None = None

    @model_validator(mode="after")
    def withhold_private_settings(self):
        if self.config is not None:
            revision = withheld_config_revision(
                self.config_kind, self.provider, self.id, self.config
            )
            if revision is not None:
                self.config = None
                self.withheld_config_revision = revision
        return self
