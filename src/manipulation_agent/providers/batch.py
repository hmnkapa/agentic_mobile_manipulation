"""Provider selection and immutable, nonsecret configuration for batch attempts."""
import json
from pathlib import Path

from . import ProviderError, resolve_provider
from ..episode_limits import validate_episode_limits


def resolve_manifest_provider(manifest, worker, *, require_credentials=True):
    if not manifest.get('api_provider'):
        return None
    if manifest.get('controller_client', 'codex_cli') != 'codex_cli':
        raise ProviderError('invalid_configuration', 'API providers require the Codex controller')
    policy = manifest.get('episode_budget_policy')
    if policy == 'configured_limits':
        try:
            limits = validate_episode_limits(manifest.get('episode_limits'))
        except ValueError as exc:
            raise ProviderError('invalid_configuration', str(exc)) from None
        if manifest.get('model_timeout_seconds') != limits['timeout_seconds']:
            raise ProviderError('invalid_configuration', 'Model timeout differs from configured episode limits')
    elif policy != 'unbounded':
        raise ProviderError('invalid_configuration', 'API provider batches require an explicit unbounded or configured_limits episode policy')
    return resolve_provider(
        api_provider=manifest['api_provider'],
        provider_config=worker.get('provider_config') or manifest.get('provider_config'),
        model=manifest.get('model'), reasoning_effort=manifest.get('model_reasoning_effort'),
        legacy_profile=worker.get('model_provider_profile') or manifest.get('model_provider_profile'),
        gateway=worker.get('model_provider_gateway') or manifest.get('model_provider_gateway'),
        require_credentials=require_credentials)


def frozen_controller_options(provider, controller_output):
    """Freeze the resolved settings, not a mutable user configuration path."""
    settings = {'provider': provider.id, 'model': provider.model,
                'reasoning_effort': provider.reasoning_effort,
                'base_url': provider.base_url, 'env_key': provider.env_key}
    for key in ('request_max_retries', 'stream_max_retries', 'stream_idle_timeout_ms'):
        if getattr(provider, key) is not None:
            settings[key] = getattr(provider, key)
    text = ''.join(key + ' = ' + json.dumps(value) + '\n' for key, value in settings.items())
    output = Path(controller_output)
    path = output.parent / (output.name + '.provider.toml')
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('x') as stream:
            stream.write(text)
    except FileExistsError:
        if path.read_text() != text:
            raise ProviderError('configuration_changed', 'Frozen attempt provider configuration changed')
    options = ['--api-provider', provider.id, '--provider-config', str(path)]
    if provider.gateway:options += ['--model-provider-gateway', provider.gateway]
    return options


def verify_frozen_provider(saved, provider):
    if saved and saved != provider.public_record():
        raise ProviderError('configuration_changed', 'Provider configuration differs from the frozen attempt')
