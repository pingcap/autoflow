"""Read and replace historical SDK settings without returning private options."""

import hmac
import json
from typing import ClassVar

from pydantic import model_validator

from app.security.provider_config import (
    COMMON,
    ENDPOINT_FIELDS,
    PROVIDER_FIELDS,
    ProviderConfigurationError,
    config_fields,
    endpoint_origin,
    generation_fields,
)


def _visible_generation_option(field, value):
    if field == "stop" and isinstance(value, list):
        return all(isinstance(item, str) for item in value)
    if field == "response_format" and isinstance(value, dict):
        return set(value) == {"type"} and value["type"] in ("text", "json_object")
    return not isinstance(value, (list, dict))


def _visible_config(kind, provider, config):
    if config is None or config == []:
        return True
    if (
        not isinstance(config, dict)
        or kind not in COMMON
        or provider not in PROVIDER_FIELDS
    ):
        return False
    allowed = config_fields(kind, provider)
    if kind == "embedding" and provider == "ollama":
        allowed = allowed | {"api_base"}  # Historical alias for base_url.
    for field, value in config.items():
        if field not in allowed:
            return False
        if field in ENDPOINT_FIELDS:
            try:
                endpoint_origin(value)
            except ProviderConfigurationError:
                return False
        elif field in ("additional_kwargs", "ollama_additional_kwargs"):
            if not isinstance(value, dict) or set(value) - generation_fields(
                kind, provider
            ):
                return False
            if not all(_visible_generation_option(k, v) for k, v in value.items()):
                return False
        elif isinstance(value, (list, dict)):
            return False
    return True


def withheld_config_revision(kind, provider, model_id, config):
    provider = getattr(provider, "value", provider)
    if _visible_config(kind, provider, config):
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
