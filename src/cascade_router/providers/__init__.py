"""Model providers and a factory that builds one from a tier."""

from __future__ import annotations

from cascade_router.policy import Tier
from cascade_router.providers.anthropic import AnthropicProvider
from cascade_router.providers.base import Provider, ProviderError
from cascade_router.providers.openai_compatible import OpenAICompatibleProvider

__all__ = [
    "AnthropicProvider",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderError",
    "build_provider",
]


def build_provider(tier: Tier) -> Provider:
    """Create the provider a tier describes."""
    opts = dict(tier.options)
    if tier.provider == "anthropic":
        return AnthropicProvider(
            model=tier.model,
            effort=opts.get("effort"),
            timeout=opts.get("timeout"),
        )
    if tier.provider == "openai_compatible":
        return OpenAICompatibleProvider(
            model=tier.model,
            base_url=opts.get("base_url", "http://localhost:8080/v1"),
            api_key=opts.get("api_key"),
            timeout=float(opts.get("timeout", 120.0)),
        )
    raise ValueError(f"unknown provider {tier.provider!r}")
