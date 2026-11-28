import pytest

from autoflow.configs.models.providers import ModelProviders
from autoflow.configs.models.providers.openai import OpenAIConfig
from autoflow.models.manager import ModelManager


def test_separate_managers_keep_their_own_provider_configuration():
    first = ModelManager()
    second = ModelManager()
    provider = ModelProviders.OPENAI
    first_config = OpenAIConfig(api_key="fixture-first")
    second_config = OpenAIConfig(api_key="fixture-second")

    first.registry_provider(provider, first_config)
    with pytest.raises(ValueError, match="not found"):
        second.get_provider_config(provider)
    second.registry_provider(provider, second_config)
    assert first.get_provider_config(provider) is first_config
    assert second.get_provider_config(provider) is second_config
