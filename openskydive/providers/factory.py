"""Provider construction from Settings (tiered: L2 local + L3 external)."""

from __future__ import annotations

from ..config import PROVIDER_DEFAULTS, Settings
from .anthropic import AnthropicProvider
from .base import Provider, ProviderError
from .codex_server import CodexAppServer
from .compact_adapter import CompactAdapterProvider
from .gemini import GeminiProvider
from .mock import MockProvider
from .openai_compat import OpenAICompatProvider


def provider_label(provider: str) -> str:
    return PROVIDER_DEFAULTS.get(provider, {}).get("label", provider)


def _create_external(settings: Settings) -> Provider:
    name = settings.provider
    model = settings.effective_model
    base_url = settings.effective_base_url
    api_key = settings.effective_api_key
    if name == "mock":
        return MockProvider()
    if name in {"openai", "deepseek"}:
        return OpenAICompatProvider(
            model=model,
            base_url=base_url,
            api_key=api_key,
            reuse_connections=True,
            tool_calling=bool(getattr(settings, "openai_tool_calling", True)),
        )
    if name == "anthropic":
        return AnthropicProvider(model=model, base_url=base_url, api_key=api_key)
    if name == "gemini":
        return GeminiProvider(model=model, base_url=base_url, api_key=api_key)
    raise ProviderError(f"Unknown provider '{name}'")


def create_provider(settings: Settings, *, codex_server: CodexAppServer | None = None) -> Provider:
    """Build the L3 external provider and optional L2 local provider, wrapped in TieredProvider."""
    if settings.provider == "codex":
        # A separate opt-in connection. Never route these screenshots through
        # an HTTP fallback or a local tier from a previous configuration.
        from .codex import CodexProvider

        return CodexProvider(model=settings.effective_model, fast=settings.codex_fast, server=codex_server)

    # Local import avoids a circular import when openskydive.tiers is imported first.
    from ..tiers import TierPolicy, TieredProvider

    l3 = _create_external(settings)
    l2: Provider | None = None
    if settings.l2_base_url:
        is_compact = settings.l2_format != "json"
        raw_l2 = OpenAICompatProvider(
            model=settings.l2_model or "local-omni",
            base_url=settings.l2_base_url,
            api_key=settings.effective_l2_api_key or "local",
            compact=is_compact,
            training_prompt=not is_compact,
            compact_thought=bool(getattr(settings, "l2_compact_thought", False)),
            kv_mode=str(getattr(settings, "l2_kv_mode", "auto") or "auto"),
            reuse_connections=True,
        )
        l2 = CompactAdapterProvider(raw_l2) if is_compact else raw_l2
    elif settings.tier_mode == "L1" and settings.provider == "mock":
        # The offline demo already has a local scripted action provider.
        l2 = MockProvider()
    policy = TierPolicy(mode=settings.tier_mode, latency_budget_ms=settings.tier_latency_budget_ms)
    return TieredProvider(l2=l2, l3=l3, policy=policy)
