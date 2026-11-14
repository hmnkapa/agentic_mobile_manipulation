"""CPU-only provider contracts; credentials are referenced, never materialized."""
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from ipaddress import ip_address
from urllib.parse import urlsplit


class ProviderError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require_codex_version(version):
    """The API capability/catalog path is validated on Codex 0.165 and newer."""
    match = re.search(r'\b(\d+)\.(\d+)\.(\d+)\b', version or '')
    if not match or tuple(map(int, match.groups())) < (0, 165, 0):
        raise ProviderError('codex_unsupported', 'API providers require Codex CLI 0.165.0 or newer')


def validate_endpoint(value, *, gateway=False):
    if not isinstance(value, str):
        raise ProviderError('invalid_configuration', 'Provider endpoint must be a URL')
    try:
        parsed = urlsplit(value)
        parsed.port
    except ValueError:
        raise ProviderError('invalid_configuration', 'Invalid provider URL') from None
    try:
        private_http = parsed.scheme == 'http' and ip_address(parsed.hostname).is_private
    except ValueError:
        private_http = False
    valid = (parsed.scheme == 'http' and parsed.hostname in {'127.0.0.1', '::1'}
             and parsed.path in {'', '/'}) if gateway else (parsed.scheme == 'https' or private_http)
    if (not valid or not parsed.netloc or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment):
        label = 'Provider gateway must be a loopback HTTP base URL without credentials or path' if gateway else (
            'Provider endpoint must be HTTPS or private-network HTTP without embedded credentials')
        raise ProviderError('invalid_configuration', label)
    return value.rstrip('/')


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    name: str
    model: str
    base_url: str
    env_key: str
    reasoning_levels: tuple[str, ...]
    context_window: int
    reasoning_summary: str = 'none'
    image_detail_original: bool = False
    remote_compaction: str | None = 'unsupported'

    def catalog(self):
        # Declare model metadata independently from provider request settings.
        # Summary behavior is set explicitly by codex_overrides.
        return {'models': [{
            'slug': self.model, 'display_name': self.model, 'description': self.name,
            'default_reasoning_level': 'low',
            'supported_reasoning_levels': [{'effort': level, 'description': level}
                                          for level in self.reasoning_levels],
            'context_window': self.context_window, 'effective_context_window_percent': 95,
            'supports_image_detail_original': self.image_detail_original,
            'input_modalities': ['text', 'image'], 'shell_type': 'default',
            'visibility': 'list', 'supported_in_api': True, 'priority': 1,
            'base_instructions': '', 'support_verbosity': False,
            'experimental_supported_tools': [],
            'truncation_policy': {'mode': 'bytes', 'limit': 10000},
        }]}


@dataclass(frozen=True)
class ResolvedProvider:
    id: str
    profile: str
    model: str
    reasoning_effort: str | None
    name: str
    base_url: str
    env_key: str | None
    requires_openai_auth: bool = False
    wire_api: str = 'responses'
    gateway: str | None = None
    request_max_retries: int | None = None
    stream_max_retries: int | None = None
    stream_idle_timeout_ms: int | None = None
    spec: ProviderSpec | None = None

    def check_credentials(self, environ=None):
        environ = os.environ if environ is None else environ
        if self.env_key and not environ.get(self.env_key):
            raise ProviderError('credential_missing', 'Provider credential environment absent: ' + self.env_key)

    def public_record(self):
        record = json.loads(json.dumps(asdict(self)))
        record['credential_storage'] = 'environment_reference_only'
        record['configuration_sha256'] = hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        return record

    def codex_overrides(self, output):
        prefix = 'model_providers.' + self.profile + '.'
        result = {'model_provider': self.profile}
        for key in ('name', 'base_url', 'env_key', 'requires_openai_auth', 'wire_api',
                    'request_max_retries', 'stream_max_retries', 'stream_idle_timeout_ms'):
            value = (self.gateway or self.base_url) if key == 'base_url' else getattr(self, key)
            if value is not None:
                result[prefix + key] = value
        if self.env_key:
            result['cli_auth_credentials_store'] = 'ephemeral'
        if self.spec:
            catalog = Path(output).resolve() / 'provider_model_catalog.json'
            catalog.write_text(json.dumps(self.spec.catalog(), indent=2) + '\n')
            result.update(model_catalog_json=str(catalog), model_context_window=self.spec.context_window,
                          model_reasoning_summary=self.spec.reasoning_summary)
            if self.spec.remote_compaction:
                result[prefix + 'capabilities.remote_compaction'] = self.spec.remote_compaction
        return result


def validate_settings(settings):
    """Validate without echoing configuration values that might contain secrets."""
    for key in ('request_max_retries', 'stream_max_retries', 'stream_idle_timeout_ms'):
        if key in settings and (type(settings[key]) is not int or settings[key] < 0):
            raise ProviderError('invalid_configuration', 'Provider retry and timeout options must be nonnegative integers')
    env_key = settings.get('env_key')
    if env_key is not None and (not isinstance(env_key, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', env_key)):
        raise ProviderError('invalid_configuration', 'Invalid provider credential environment name')
    validate_endpoint(settings['base_url'])


def classify_error(events):
    terminal = next((e for e in reversed(events) if e.get('type') in {'turn.failed', 'turn.completed'}), None)
    if not terminal or terminal.get('type') != 'turn.failed':
        return None
    message = str(terminal.get('message') or terminal.get('error') or '').lower()
    for category, pattern in (
        ('quota_exhausted', r'insufficient[_ -]*(?:quota|balance)|quota[_ -]*(?:exceeded|exhausted)|exceeded.{0,20}quota|arrearage|credit balance|balance.{0,12}(?:exhausted|insufficient)|余额不足|额度用尽'),
        ('authentication', r'\b401\b|invalid[_ ]api[_ ]key|unauthorized'),
        ('permission', r'\b403\b|permission_denied|access_denied'),
        ('model_unavailable', r'\b404\b|model[_ ]not[_ ]found|model.{0,30}(?:unavailable|retired|does not exist)'),
        ('invalid_request', r'\b400\b|invalid_request_error'),
    ):
        if re.search(pattern, message):
            return {'category': category, 'retryable': False}
    retryable = bool(re.search(r'\b(?:429 too many requests|(?:status|http) (?:429|500|502|503|504)\b)', message)
                     or 'api_key_concurrency_queue_' in message
                     or 'stream disconnected before completion' in message)
    return {'category': 'transient_service' if retryable else 'unknown', 'retryable': retryable}
