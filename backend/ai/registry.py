from __future__ import annotations

"""Provider registry and model defaults."""

from collections.abc import Callable

from backend.ai.base import AIProvider, AIProviderError
from backend.config import settings

DEFAULT_MODELS = {
    "anthropic": {
        "layer1": "claude-haiku-4-5-20251001",
        "layer2": "claude-sonnet-4-5-20250929",
    },
    "openai": {
        "layer1": "gpt-5.4-mini",
        "layer2": "gpt-5.5",
    },
    "gemini": {
        "layer1": "gemini-2.5-flash",
        "layer2": "gemini-2.5-flash",
    },
}

_FACTORY_OVERRIDES: dict[str, Callable[[], AIProvider]] = {}


def register_provider(name: str, factory: Callable[[], AIProvider]) -> None:
    """Register a provider factory, primarily for tests."""
    _FACTORY_OVERRIDES[_normalize_name(name)] = factory


def get_provider(name: str | None = None) -> AIProvider:
    provider_name = _normalize_name(name or settings.ai_provider)
    if provider_name in _FACTORY_OVERRIDES:
        return _FACTORY_OVERRIDES[provider_name]()

    if provider_name == "anthropic":
        from backend.ai.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider()
    if provider_name == "openai":
        from backend.ai.providers.openai_provider import OpenAIProvider

        return OpenAIProvider()
    if provider_name == "gemini":
        from backend.ai.providers.gemini_provider import GeminiProvider

        return GeminiProvider()

    supported = ", ".join(sorted(DEFAULT_MODELS))
    raise AIProviderError(f"Unsupported AI_PROVIDER={provider_name!r}. Use one of: {supported}.")


def get_layer_model(layer: str, provider_name: str | None = None) -> str:
    provider = _normalize_name(provider_name or settings.ai_provider)
    override = settings.ai_layer1_model if layer == "layer1" else settings.ai_layer2_model
    if override:
        return override
    try:
        return DEFAULT_MODELS[provider][layer]
    except KeyError as exc:
        raise AIProviderError(f"No default model configured for provider={provider!r}, layer={layer!r}.") from exc


def _normalize_name(name: str) -> str:
    return (name or "anthropic").strip().lower()
