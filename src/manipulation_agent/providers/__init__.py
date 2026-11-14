"""Parallel API providers for the shared Codex/MCP controller."""
import os
from pathlib import Path
import re
import tomllib

from . import kimi, openai, qwen
from .base import ProviderError, ResolvedProvider, classify_error, validate_endpoint, validate_settings, require_codex_version

SPECS = {module.SPEC.id: module.SPEC for module in (openai, kimi, qwen)}
CONFIG_KEYS = {'provider', 'model', 'reasoning_effort', 'base_url', 'env_key',
               'request_max_retries', 'stream_max_retries', 'stream_idle_timeout_ms'}


def resolve_provider(*, api_provider=None, provider_config=None, model=None, reasoning_effort=None,
                     legacy_profile=None, gateway=None, require_credentials=True):
    if provider_config and not api_provider:
        raise ProviderError('invalid_configuration', 'provider_config requires api_provider')
    if api_provider and legacy_profile:
        raise ProviderError('invalid_configuration', 'api_provider and model_provider_profile are mutually exclusive')
    if gateway:
        gateway = validate_endpoint(gateway, gateway=True)
    if api_provider:
        if not isinstance(api_provider, str) or api_provider not in SPECS:
            raise ProviderError('invalid_configuration', 'Unsupported API provider')
        spec = SPECS[api_provider]
        settings = {}
        if provider_config:
            try:
                settings = tomllib.loads(Path(provider_config).read_text())
            except (OSError, ValueError):
                raise ProviderError('invalid_configuration', 'Cannot read provider TOML configuration') from None
            if set(settings) - CONFIG_KEYS:
                raise ProviderError('invalid_configuration', 'Provider configuration contains unsupported fields; use env_key for credentials')
            if settings.get('provider', api_provider) != api_provider:
                raise ProviderError('invalid_configuration', 'Provider configuration identity mismatch')
        selected_model = model if model is not None else settings.get('model', spec.model)
        effort = reasoning_effort if reasoning_effort is not None else settings.get('reasoning_effort', 'low')
        if selected_model != spec.model:
            raise ProviderError('model_unsupported', 'API preset requires its declared model; add a model capability definition before selecting another model')
        if effort not in spec.reasoning_levels:
            raise ProviderError('reasoning_unsupported', 'Reasoning effort is unsupported by the selected API model')
        settings = {'base_url': spec.base_url, 'env_key': spec.env_key, **settings}
        validate_settings(settings)
        if not settings.get('env_key'):
            raise ProviderError('invalid_configuration', 'API provider requires a credential environment name')
        resolved = ResolvedProvider(spec.id, 'mas_' + spec.id, selected_model, effort, spec.name,
                                    settings['base_url'].rstrip('/'), settings['env_key'], gateway=gateway, spec=spec,
                                    **{key: settings[key] for key in ('request_max_retries', 'stream_max_retries',
                                                                     'stream_idle_timeout_ms') if key in settings})
    elif legacy_profile:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', legacy_profile):
            raise ProviderError('invalid_configuration', 'Invalid model provider profile')
        root = Path(os.environ.get('CODEX_HOME', str(Path.home() / '.codex')))
        try:
            data = tomllib.loads((root / 'config.toml').read_text())
        except (OSError, ValueError):
            raise ProviderError('invalid_configuration', 'Cannot read Codex provider configuration') from None
        settings = data.get('model_providers', {}).get(legacy_profile)
        if not isinstance(settings, dict) or not all(k in settings for k in ('name', 'base_url', 'wire_api')):
            raise ProviderError('invalid_configuration', 'Codex model provider profile is incomplete')
        validate_settings(settings)
        resolved = ResolvedProvider('legacy_codex_profile', legacy_profile, model or 'gpt-6.1-sol',
                                    reasoning_effort, settings['name'], settings['base_url'], settings.get('env_key'),
                                    requires_openai_auth=False if settings.get('env_key') else settings.get('requires_openai_auth', False),
                                    wire_api=settings['wire_api'], gateway=gateway,
                                    **{key: settings[key] for key in ('request_max_retries', 'stream_max_retries',
                                                                     'stream_idle_timeout_ms') if key in settings})
    else:
        if gateway:
            raise ProviderError('invalid_configuration', 'A provider gateway requires an explicit Codex provider profile or API provider')
        return None
    if require_credentials:
        resolved.check_credentials()
    return resolved
