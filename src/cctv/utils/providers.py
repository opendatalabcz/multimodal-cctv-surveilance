from __future__ import annotations

from dataclasses import replace

from cctv.config.models import AgentConfig, model_by_id
from cctv.utils.azure import AzureOpenAIConfig, load_azure_openai_config, resolve_azure_config
from cctv.utils.openrouter import OpenRouterConfig, load_openrouter_config

ChatConfig = AzureOpenAIConfig | OpenRouterConfig


def provider_has_credentials(provider: str) -> bool:
    """Return True if the environment holds credentials for ``provider``."""
    if provider == "azure":
        cfg = load_azure_openai_config()
        return bool(cfg.api_key and cfg.endpoint)
    if provider == "openrouter":
        cfg = load_openrouter_config()
        return bool(cfg.api_key)
    return False


OPENROUTER_FALLBACK_MODEL = "qwen/qwen3.8-flash"


def filter_config_for_available_providers(agent_config: AgentConfig) -> AgentConfig:
    """Hide models whose provider lacks API credentials when at least one provider is configured.

    When no provider credentials are set at all (for example in offline tests or
    before ``.env`` is populated), all catalog-enabled models remain visible.
    """
    enabled = [m for m in agent_config.models if m.enabled]
    configured_ids = {m.id for m in enabled if provider_has_credentials(m.provider)}
    if not configured_ids:
        return agent_config

    filtered_models = [
        m if (not m.enabled or m.id in configured_ids) else m.model_copy(update={"enabled": False})
        for m in agent_config.models
    ]
    selected_model = agent_config.model
    if selected_model not in configured_ids:
        if OPENROUTER_FALLBACK_MODEL in configured_ids:
            selected_model = OPENROUTER_FALLBACK_MODEL
        else:
            selected_model = next(m.id for m in filtered_models if m.enabled)
    return agent_config.model_copy(update={"models": filtered_models, "model": selected_model})


def resolve_model_config(
    agent_config: AgentConfig,
    azure: AzureOpenAIConfig | None = None,
) -> ChatConfig:
    """Return credentials and endpoint for the selected catalog model.

    Each provider has its own client; unknown providers raise before any request.
    """
    selected = model_by_id(agent_config.models, agent_config.model)
    if selected is None:
        raise ValueError(f"Unknown model: {agent_config.model}")
    if selected.provider == "azure":
        return resolve_azure_config(agent_config, azure=azure)
    if selected.provider == "openrouter":
        return replace(load_openrouter_config(), model=selected.id)
    raise ValueError(f"Unsupported model provider: {selected.provider}")
