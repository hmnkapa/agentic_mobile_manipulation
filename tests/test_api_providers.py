"""Provider contracts plus real Codex -> fake Responses -> real stdio MCP."""
from contextlib import contextmanager
from dataclasses import asdict, replace
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest

from manipulation_agent.clients import ClientConfig, get_adapter
from manipulation_agent.providers import SPECS, ProviderError, classify_error, resolve_provider
from manipulation_agent.providers.batch import frozen_controller_options, verify_frozen_provider
from manipulation_agent.providers.probe import run_probe
from manipulation_agent.providers.probe_mcp import ProbeEpisode, view_colors
from manipulation_agent.tools import tool_specs
from manipulation_agent.vision_policy import system_prompt


@pytest.mark.parametrize('name', list(SPECS))
def test_parallel_presets_keep_model_effort_and_credential_references(name, tmp_path, monkeypatch):
    spec = SPECS[name]
    monkeypatch.setenv(spec.env_key, 'test-secret-not-in-records')
    provider = resolve_provider(api_provider=name)
    config = ClientConfig('codex', provider.model, 'fixture', 'python', ['-m', 'fixture'], tmp_path,
                          reasoning_effort=provider.reasoning_effort, api_provider=name)
    prepared = get_adapter('codex').prepare_project(config, system_prompt('minimal'),
                                                    [t['name'] for t in tool_specs('minimal')])
    assert provider.model == spec.model
    assert provider.reasoning_effort == 'low'
    assert provider.wire_api == 'responses'
    assert provider.requires_openai_auth is False
    assert 'test-secret-not-in-records' not in str(prepared)
    assert 'test-secret-not-in-records' not in json.dumps(provider.public_record())
    assert json.loads((tmp_path / 'provider_model_catalog.json').read_text())['models'][0]['input_modalities'] == ['text', 'image']
    assert f'model_providers.mas_{name}.env_key="{spec.env_key}"' in prepared.argv
    assert 'model_reasoning_effort="low"' in prepared.argv
    assert get_adapter('codex').prepare_resume(prepared, '01a12027-d1b5-7c40-a929-4936344a9ad5',
                                              'Continue').provider == prepared.provider


def test_configuration_precedence_and_per_model_reasoning_validation(tmp_path):
    config = tmp_path / 'settings.toml'
    config.write_text('provider="kimi"\nreasoning_effort="high"\nenv_key="CUSTOM_KIMI_KEY"\n')
    selected = resolve_provider(api_provider='kimi', provider_config=config, require_credentials=False)
    assert selected.reasoning_effort == 'high'
    assert selected.env_key == 'CUSTOM_KIMI_KEY'
    assert resolve_provider(api_provider='kimi', provider_config=config, reasoning_effort='low',
                            require_credentials=False).reasoning_effort == 'low'
    for kwargs in ({'reasoning_effort': 'medium'}, {'model': 'typo-kimi'},
                   {'legacy_profile': 'legacy'}, {'api_provider': 'unknown'}):
        with pytest.raises(ProviderError):
            resolve_provider(**{'api_provider': 'kimi', **kwargs}, require_credentials=False)
    with pytest.raises(ProviderError):
        resolve_provider(provider_config=config)
    config.write_text('api_key="should-not-be-echoed"\n')
    with pytest.raises(ProviderError) as error:
        resolve_provider(api_provider='kimi', provider_config=config, require_credentials=False)
    assert 'should-not-be-echoed' not in str(error.value)


@pytest.mark.parametrize('name', list(SPECS))
def test_qwen_process_and_resume_connect_directly_without_changing_parent_environment(name, tmp_path, monkeypatch):
    from manipulation_agent.clients.base import run_process
    proxy_keys = ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy')
    for key in proxy_keys:
        monkeypatch.setenv(key, 'http://127.0.0.1:1')
    monkeypatch.setenv('NO_PROXY', 'localhost')
    monkeypatch.setenv('no_proxy', 'localhost')
    monkeypatch.setenv(SPECS[name].env_key, 'dummy-inherited-credential')
    before = {key: os.environ[key] for key in (*proxy_keys, 'NO_PROXY', 'no_proxy')}
    adapter = get_adapter('codex')
    config = ClientConfig('codex', SPECS[name].model, 'fixture', 'python', [], tmp_path, api_provider=name)
    project = adapter.prepare_project(config, 'fixture', ['initialize', 'act', 'finish'])
    resumed = adapter.prepare_resume(project, '01a12027-d1b5-7c40-a929-4936344a9ad5', 'Continue')
    assert resumed.env_overlay == project.env_overlay
    assert SPECS[name].env_key not in project.env_overlay
    for index, prepared in enumerate((project, resumed)):
        output = tmp_path / f'environment-{index}'
        output.mkdir()
        code = ('import json,os; print(json.dumps({"type":"environment_probe",'
                '"environment":{key:os.environ.get(key) for key in ' + repr(tuple(before)) + '},'
                '"credential_present":bool(os.environ.get(' + repr(SPECS[name].env_key) + '))}))')
        probe = replace(prepared, argv=[sys.executable, '-c', code], cwd=None, stdin=None)
        result = run_process(probe, output, 5)
        assert result.returncode == 0
        record = json.loads((output / 'model_events.jsonl').read_text())
        assert record['credential_present'] is True
        if name == 'qwen':
            assert all(record['environment'][key] == '' for key in proxy_keys)
            assert record['environment']['NO_PROXY'] == record['environment']['no_proxy'] == '*'
        else:
            assert record['environment'] == before
    assert {key: os.environ[key] for key in before} == before


@pytest.mark.parametrize('name', list(SPECS))
def test_api_providers_share_codex_prefix_without_legacy_provider_flags(name, tmp_path):
    from manipulation_agent.clients.controller import controller_prefix, controller_options
    provider = resolve_provider(api_provider=name, gateway='http://127.0.0.1:43001',
                                require_credentials=False)
    manifest = {'api_provider': name, 'controller_client': 'codex_cli',
                'model_reasoning_effort': 'low', 'episode_budget_policy': 'unbounded'}
    worker = {'model_provider_gateway': 'http://127.0.0.1:43001', 'isolate_client_storage': True}
    assert controller_prefix(tmp_path, manifest, worker)[-1] == str(tmp_path / 'scripts/run_codex_controller.py')
    flags = frozen_controller_options(provider, tmp_path / 'controller')
    command = flags + controller_options(manifest, worker)
    assert command[:2] == ['--api-provider', name]
    assert command.count('--model-provider-gateway') == 1
    assert command[command.index('--model-provider-gateway') + 1] == worker['model_provider_gateway']
    assert '--reasoning-effort' in command and '--isolate-client-storage' in command


@pytest.mark.parametrize('client', ['qwen_cli', 'kimi_cli', 'opencode_cli'])
def test_cloud_api_cannot_select_a_native_or_vendor_cli(client, tmp_path):
    from manipulation_agent.clients.controller import controller_prefix
    with pytest.raises(ValueError, match='Codex'):
        controller_prefix(tmp_path, {'api_provider': 'kimi', 'controller_client': client}, {})


@pytest.mark.parametrize('endpoint', ['https://key@host/v1', 'https://host/v1?token=secret',
                                     'ftp://host/v1', 'http://public.example/v1', 'https://host:bad/v1'])
def test_endpoint_errors_never_echo_embedded_credentials(endpoint, tmp_path):
    config = tmp_path / 'settings.toml'
    config.write_text('base_url=' + json.dumps(endpoint))
    with pytest.raises(ProviderError) as error:
        resolve_provider(api_provider='qwen', provider_config=config, require_credentials=False)
    assert 'secret' not in str(error.value)
    assert 'key@host' not in str(error.value)


def test_missing_credentials_fail_before_mcp_or_model_and_are_recorded(tmp_path, monkeypatch):
    monkeypatch.delenv('KIMI_API_KEY', raising=False)
    with patch('manipulation_agent.clients.codex.CodexAdapter.prepare_project') as prepare:
        record = run_probe('kimi', tmp_path / 'probe')
    prepare.assert_not_called()
    assert record['status'] == 'not_validated'
    assert record['error']['code'] == 'credential_missing'
    assert record['task_success'] is None
    assert (tmp_path / 'probe' / 'probe.json').exists()


def test_frozen_attempt_config_cannot_silently_change(tmp_path):
    provider = resolve_provider(api_provider='qwen', require_credentials=False)
    saved = json.loads(json.dumps(provider.public_record()))
    verify_frozen_provider(saved, provider)
    output = tmp_path / 'controllers' / 'attempt'
    options = frozen_controller_options(provider, output)
    frozen = Path(options[-1])
    assert frozen_controller_options(provider, output) == options
    assert resolve_provider(api_provider='qwen', provider_config=frozen,
                            require_credentials=False).public_record() == saved
    frozen.write_text('base_url="https://different.invalid/v1"\n')
    with pytest.raises(ProviderError, match='Frozen'):
        frozen_controller_options(provider, output)
    with pytest.raises(ProviderError, match='frozen'):
        verify_frozen_provider({**saved, 'model': 'different'}, provider)


@pytest.mark.parametrize('message, category, retryable', [
    ('HTTP 429 insufficient_quota', 'quota_exhausted', False),
    ('HTTP 429 InsufficientBalance', 'quota_exhausted', False),
    ('HTTP 429 AllocationQuotaExceeded', 'quota_exhausted', False),
    ('HTTP 429 rate_limit_exceeded', 'transient_service', True),
    ('unexpected status 401 Unauthorized', 'authentication', False),
    ('HTTP 403 Forbidden', 'permission', False),
    ('HTTP 404 model_not_found', 'model_unavailable', False),
    ('HTTP 400 unsupported reasoning effort', 'invalid_request', False),
    ('stream disconnected before completion', 'transient_service', True),
])
def test_terminal_error_classification(message, category, retryable):
    events = [{'type': 'turn.failed', 'error': {'message': message}}]
    assert classify_error(events) == {'category': category, 'retryable': retryable}
    assert classify_error(events + [{'type': 'turn.completed'}]) is None


def test_fixture_checks_failure_feedback_and_both_four_view_snapshots(tmp_path):
    seed = 174
    episode = ProbeEpisode(tmp_path, seed)
    assert len(episode.call('initialize', {})['content']) == 9
    args = {'primitive': 'wait', 'target': None, 'revision': 0,
            'placement_yaw_degrees': None, 'wait_seconds': .1}
    first = json.loads(episode.call('act', args)['content'][0]['text'])
    assert first['error']['code'] == 'diagnostic_retry'
    args['revision'] = 1
    second = json.loads(episode.call('act', args)['content'][0]['text'])
    assert second['ok']
    reason = {'initial': view_colors(seed, 0), 'final': view_colors(seed, 2),
              'feedback_token': second['feedback_token']}
    finished = episode.call('finish', {'outcome': 'achieved', 'reason': json.dumps(reason)})
    assert json.loads(finished['content'][0]['text'])['closed']


def _objects(value):
    if isinstance(value, str):
        try:
            yield from _objects(json.loads(value))
        except (ValueError, TypeError):
            pass
    elif isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _objects(child)


@contextmanager
def fake_responses(seed, *, fail=None):
    state = {'payloads': [], 'requests': 0, 'starts': []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            payload = json.loads(body)
            state['payloads'].append(payload)
            state['requests'] += 1
            state['starts'].append(time.monotonic())
            number = state['requests']
            if fail == 'authentication':
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"invalid API key","code":"invalid_api_key"}}')
                return
            if fail == 'stream':
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(b'event: response.created\ndata: {"type":"response.created","response":{"id":"broken","status":"in_progress","output":[]}}\n\n')
                return
            tool = {}
            for t in payload.get('tools', []):
                if t.get('type') == 'function':
                    tool[t['name'].rsplit('__', 1)[-1]] = (None, t['name'])
                elif t.get('type') == 'namespace':
                    for child in t.get('tools', []):
                        tool[child['name']] = (t['name'], child['name'])
            if number == 1:
                name, args = 'initialize', {}
            elif number in (2, 3):
                name, args = 'act', {'primitive': 'wait', 'target': None, 'revision': number - 2,
                                    'placement_yaw_degrees': None, 'wait_seconds': .1}
            elif number == 4:
                tokens = [o['feedback_token'] for o in _objects(payload.get('input')) if o.get('feedback_token')]
                reason = {'initial': view_colors(seed, 0), 'final': view_colors(seed, 2),
                          'feedback_token': tokens[-1] if tokens else 'missing'}
                name, args = 'finish', {'outcome': 'achieved', 'reason': json.dumps(reason)}
            else:
                name, args = None, None
            if name:
                namespace, function_name = tool.get(name, (None, 'missing_' + name))
                item = {'id': f'fc_{number}', 'type': 'function_call', 'name': function_name,
                        'call_id': f'call_{number}', 'arguments': json.dumps(args), 'status': 'completed'}
                if namespace:item['namespace'] = namespace
            else:
                item = {'id': 'msg_final', 'type': 'message', 'role': 'assistant', 'status': 'completed',
                        'content': [{'type': 'output_text', 'text': 'Diagnostic finished.', 'annotations': []}]}
            response = {'id': f'resp_{number}', 'object': 'response', 'created_at': 1,
                        'status': 'completed', 'model': payload['model'], 'output': [item],
                        'usage': {'input_tokens': 10, 'output_tokens': 10, 'total_tokens': 20}}
            events = [
                {'type': 'response.created', 'response': {**response, 'status': 'in_progress', 'output': []}},
                {'type': 'response.output_item.added', 'output_index': 0, 'item': item},
                {'type': 'response.output_item.done', 'output_index': 0, 'item': item},
                {'type': 'response.completed', 'response': response},
            ]
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for event in events:
                self.wfile.write(('event: ' + event['type'] + '\ndata: ' + json.dumps(event) + '\n\n').encode())
                self.wfile.flush()

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1', state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.skipif(not shutil.which('codex'), reason='Real Codex CLI is required')
@pytest.mark.parametrize('name', list(SPECS))
def test_actual_codex_sends_low_and_four_rgb_then_handles_failure_feedback(name, tmp_path, monkeypatch):
    seed = 7819
    monkeypatch.setenv(SPECS[name].env_key, 'dummy-protocol-test-key')
    monkeypatch.setenv('NO_PROXY', '127.0.0.1,localhost')
    if name == 'qwen':
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
            monkeypatch.setenv(key, 'http://127.0.0.1:1')
        monkeypatch.setenv('NO_PROXY', '')
        monkeypatch.setenv('no_proxy', '')
    with fake_responses(seed) as (url, state):
        config = tmp_path / 'provider.toml'
        config.write_text('base_url=' + json.dumps(url) + '\n')
        result = run_probe(name, tmp_path / 'probe', provider_config=config, timeout=35, seed=seed)
    assert result['status'] == 'passed', json.dumps(result, indent=2)
    assert result['image_hashes_verified']
    assert result['reasoning_effort_verified']
    assert result['tools_called'] == ['initialize', 'act', 'act', 'finish']
    assert 4 <= state['requests'] <= 6
    # Codex may advertise parallel calls; the MCP server serializes ordinary
    # actions. The wire fixture issues one call per fresh observation.
    assert all((p.get('reasoning') or {}).get('effort') == 'low' for p in state['payloads'])
    assert all(p['model'] == SPECS[name].model for p in state['payloads'])
    for payload in state['payloads']:
        functions = [child for tool in payload['tools']
                     for child in (tool.get('tools', []) if tool.get('type') == 'namespace' else [tool])]
        act = next(tool for tool in functions if tool.get('name', '').rsplit('__', 1)[-1] == 'act')
        properties = act['parameters']['properties']
        target, null = properties['target']['anyOf']
        assert target['type'] == 'object' and null['type'] == 'null'
        assert target['properties']['point']['items']['type'] == 'number'
        assert [branch['type'] for branch in properties['wait_seconds']['anyOf']] == ['number', 'null']
    assert not any(t.get('name', '').endswith('__observe') for p in state['payloads'] for t in p['tools'])
    for path in (tmp_path / 'probe').rglob('*.json*'):
        assert 'dummy-protocol-test-key' not in path.read_text(), str(path)


@pytest.mark.skipif(not shutil.which('codex'), reason='Real Codex CLI is required')
@pytest.mark.parametrize('failure, category', [('authentication', 'authentication'), ('stream', 'transient_service')])
def test_actual_codex_failure_preserves_raw_evidence_without_restart(failure, category, tmp_path, monkeypatch):
    monkeypatch.setenv('KIMI_API_KEY', 'dummy-protocol-test-key')
    monkeypatch.setenv('NO_PROXY', '127.0.0.1,localhost')
    with fake_responses(100, fail=failure) as (url, state):
        config = tmp_path / 'provider.toml'
        config.write_text('base_url=' + json.dumps(url) + '\n')
        result = run_probe('kimi', tmp_path / 'probe', provider_config=config, timeout=20, seed=100)
    assert result['status'] == 'failed'
    assert result['provider_failure']['category'] == category
    assert state['requests'] == 1
    assert (tmp_path / 'probe/controller/model_events.jsonl').stat().st_size
    assert result['task_success'] is None


def _script(name):
    path = Path(__file__).resolve().parents[1] / 'scripts' / name
    spec = importlib.util.spec_from_file_location('api_test_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_controller_missing_key_preserves_requested_provider_before_mcp(tmp_path, monkeypatch):
    monkeypatch.delenv('QWEN_API_KEY', raising=False)
    controller = _script('run_codex_controller.py')
    output = tmp_path / 'controller'
    with patch.object(controller, 'check_server') as mcp, patch(
            'manipulation_agent.clients.codex.CodexAdapter.run') as model:
        code = controller.main(['--api-provider', 'qwen', '--instruction', 'fixture',
            '--mcp-command', 'fixture', '--mcp-args-json', '[]', '--output', str(output)])
    assert code == 3
    mcp.assert_not_called()
    model.assert_not_called()
    record = json.loads((output / 'controller.json').read_text())
    assert record['failure_stage'] == 'provider_preflight'
    assert record['model'] == 'qwen4-max-preview'
    assert record['model_reasoning_effort'] == 'low'
    assert record['model_provider']['env_key'] == 'QWEN_API_KEY'


def test_controller_api_defaults_unbounded_and_persists_provider(tmp_path, monkeypatch):
    from manipulation_agent.clients.types import ClientCapability, ClientRunResult
    monkeypatch.setenv('KIMI_API_KEY', 'dummy-controller-key')
    controller = _script('run_codex_controller.py')
    observed = {}
    def run(adapter, project, output, timeout, on_start):
        observed['timeout'] = timeout
        observed['provider'] = project.provider
        (output / 'model_events.jsonl').write_text(json.dumps({
            'type': 'item.completed', 'item': {'type': 'mcp_tool_call', 'server': 'manipulation',
            'tool': 'finish', 'result': {'content': [{'type': 'text', 'text': '{"ok":true,"closed":true}'}]}}}) + '\n')
        on_start(1)
        return ClientRunResult(0, False, 1.0, 0.0, 1, finish_received=True)
    output = tmp_path / 'controller'
    with patch.object(controller, 'check_server', return_value={'status': 'passed'}), patch(
            'manipulation_agent.clients.codex.CodexAdapter.probe',
            return_value=ClientCapability('codex','available','codex-cli 0.165.0')), patch(
            'manipulation_agent.clients.codex.CodexAdapter.run', new=run), patch.object(
            controller, 'export_summaries', return_value={}):
        assert controller.main(['--api-provider', 'kimi', '--instruction', 'fixture',
            '--mcp-command', 'fixture', '--mcp-args-json', '[]', '--output', str(output)]) == 0
    assert observed['timeout'] is None
    record = json.loads((output / 'controller.json').read_text())
    assert record['model_provider'] == observed['provider']
    assert record['provider_recovery']['max_resumes'] == -1
    assert record['api_provider'] == 'kimi'
    assert 'dummy-controller-key' not in (output / 'controller.json').read_text()


@pytest.mark.parametrize('provider_name', [None, 'openai', 'kimi', 'qwen'])
def test_prepare_manifest_records_exact_provider_and_new_unbounded_defaults(provider_name, tmp_path, monkeypatch):
    import hashlib
    prepare = _script('prepare_behavior100.py')
    tasks = [{'id': task, 'name': task, 'scene_model': 'fixture_scene'} for task in prepare.DERIVED]
    tasks += [{'id': f'official_{i}', 'name': f'official_{i}', 'scene_model': 'fixture_scene',
               'instruction': 'Preserved official instruction.'} for i in range(50)]
    bddl = tmp_path / 'bddl'
    caps = []
    for task in tasks:
        path = bddl / task['id']
        path.mkdir(parents=True)
        (path / 'problem0.bddl').write_bytes(b'fixture BDDL')
        caps.append({'id': task['id'], 'bddl_sha256': hashlib.sha256(b'fixture BDDL').hexdigest(),
                     'goal_predicates': [], 'candidate_capabilities': []})
    official, capabilities, output = (tmp_path / n for n in ('official.json', 'caps.json', 'manifest.json'))
    official.write_text(json.dumps(tasks))
    capabilities.write_text(json.dumps(caps))
    argv = ['prepare_behavior100.py', '--official', str(official), '--bddl', str(bddl),
            '--capabilities', str(capabilities), '--output', str(output)]
    if provider_name:
        argv += ['--api-provider', provider_name]
    with patch('sys.argv', argv):
        prepare.main()
    manifest = json.loads(output.read_text())
    assert manifest['episode_budget_policy'] == 'unbounded'
    assert manifest['max_agent_steps'] is None
    assert manifest['model_timeout_seconds'] is None
    assert manifest['model_reasoning_effort'] == 'low'
    assert manifest['model'] == SPECS[provider_name or 'openai'].model
    if provider_name:
        assert manifest['api_provider'] == provider_name
        assert manifest['controller_client'] == 'codex_cli'
    else:
        assert 'api_provider' not in manifest


def test_batch_provider_snapshot_roundtrip_and_configuration_change_detection(tmp_path, monkeypatch):
    from dataclasses import replace
    from manipulation_agent.providers.batch import resolve_manifest_provider
    monkeypatch.setenv('KIMI_API_KEY', 'dummy-batch-key')
    manifest = {'api_provider': 'kimi', 'controller_client': 'codex_cli',
                'episode_budget_policy': 'unbounded', 'model': 'kimi-k3.1-pro',
                'model_reasoning_effort': 'low'}
    provider = resolve_manifest_provider(manifest, {})
    for invalid in ({'controller_client': 'kimi_cli'}, {'episode_budget_policy': 'agent_steps'},
                    {'model': 'wrong-model'}):
        with pytest.raises(ProviderError):
            resolve_manifest_provider({**manifest, **invalid}, {})
    batch = _script('run_behavior100.py')
    runner = batch.Batch.__new__(batch.Batch)
    runner._worker_local = threading.local()
    runner._config = {'id': 'lane'}
    runner.api_providers = {'lane': provider}
    runner.environment = dict(os.environ)
    runner.update = lambda row, **values: row.update(values)
    row = {'run_id': 'fixture'}
    output = tmp_path / 'controller'
    flags = runner.provider_options(row, output)
    assert flags[:2] == ['--api-provider', 'kimi']
    assert row['model_provider'] == provider.public_record()
    restored_row = json.loads(json.dumps(row))
    assert runner.provider_options(restored_row, output) == flags
    runner.api_providers['lane'] = replace(provider, reasoning_effort='high')
    with pytest.raises(ProviderError, match='frozen'):
        runner.provider_options(restored_row, output)


def test_old_codex_rejected_before_new_api_launch():
    from manipulation_agent.providers import require_codex_version
    for version in ('unknown', 'codex-cli 0.164.0'):
        with pytest.raises(ProviderError):
            require_codex_version(version)
    require_codex_version('codex-cli 0.165.0')


def test_probe_request_pacing_retains_the_request_budget(tmp_path, monkeypatch):
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
    from manipulation_agent.providers.probe_transport import relay
    monkeypatch.setenv('NO_PROXY', '127.0.0.1,localhost')
    payload = json.dumps({'model': 'fixture', 'input': [], 'tools': []}).encode()
    with fake_responses(1) as (upstream, seen):
        with relay(upstream, tmp_path, max_requests=2, request_interval_seconds=.1) as (url, state):
            for _ in range(2):
                with urlopen(Request(url + '/responses', payload), timeout=5) as response:
                    assert response.status == 200
                    response.read()
            with pytest.raises(HTTPError) as error:
                urlopen(Request(url + '/responses', payload), timeout=5)
            assert error.value.code == 400
    assert len(seen['starts']) == 2
    assert seen['starts'][1] - seen['starts'][0] >= .09
    statuses = [json.loads(line)['http_status']
                for line in (tmp_path / 'probe_http.jsonl').read_text().splitlines()]
    assert statuses == [200, 200]


def test_direct_probe_relay_ignores_inherited_proxy(tmp_path, monkeypatch):
    from urllib.request import ProxyHandler, Request, build_opener
    from manipulation_agent.providers.probe_transport import relay
    monkeypatch.setenv('http_proxy', 'http://127.0.0.1:1')
    monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:1')
    monkeypatch.setenv('NO_PROXY', '')
    monkeypatch.setenv('no_proxy', '')
    payload = json.dumps({'model': 'fixture', 'input': [], 'tools': []}).encode()
    with fake_responses(1) as (upstream, seen):
        with relay(upstream, tmp_path, direct=True) as (url, state):
            with build_opener(ProxyHandler({})).open(Request(url + '/responses', payload), timeout=5) as response:
                assert response.status == 200
                response.read()
    assert len(seen['payloads']) == 1
    assert os.environ['http_proxy'] == 'http://127.0.0.1:1'


@pytest.mark.parametrize('interval', [-1, float('nan'), float('inf')])
def test_probe_rejects_invalid_pacing_before_creating_output(interval, tmp_path):
    output = tmp_path / 'probe'
    with pytest.raises(ValueError, match='interval'):
        run_probe('kimi', output, request_interval_seconds=interval)
    assert not output.exists()
