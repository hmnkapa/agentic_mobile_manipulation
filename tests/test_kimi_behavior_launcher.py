"""Launcher preparation fixtures; no real API, GPU or simulator is used."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def launcher(tmp_path):
    original = Path(__file__).resolve().parents[1]
    repo = tmp_path / 'checkout'
    scripts = repo / 'scripts'
    scripts.mkdir(parents=True)
    script = scripts / 'run_behavior100_kimi.sh'
    shutil.copyfile(original / 'scripts' / script.name, script)
    shutil.copyfile(original / 'scripts/launch_behavior100_api.py', scripts / 'launch_behavior100_api.py')
    (repo / 'src').symlink_to(original / 'src', target_is_directory=True)
    (scripts / 'run_behavior100.py').write_text('print("SYNTHETIC_RUNNER_ONLY")\n')
    subprocess.run(['git', 'init', '-q', str(repo)], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Fixture',
                    '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false',
                    'commit', '-qm', 'Synthetic launcher fixture'], check=True, capture_output=True)
    runtime = tmp_path / 'runtime'
    sim = runtime / 'operations/runtime_local/.venv/bin'
    sim.mkdir(parents=True)
    (sim / 'python').symlink_to(sys.executable)
    env_source = runtime / 'configs/inference/behavior_local_env.sh'
    env_source.parent.mkdir(parents=True)
    env_source.write_text('mas_local_repo=fixture\n')
    transport = runtime / 'scripts/local_worker_transport.py'
    transport.parent.mkdir()
    transport.write_text('# fixture local-v02 --env\n')
    instruction = 'Synthetic task instruction.'
    catalog = tmp_path / 'tasks.json'
    catalog.write_text(json.dumps({'official_catalog_sha256': 'synthetic-fixture', 'tasks': [
        {'index': i, 'task': 'fixture_' + str(i), 'name': 'Fixture', 'scene': 'fixture',
         'instance': 301, 'seed': 0, 'instruction': instruction,
         'instruction_sha256': hashlib.sha256(instruction.encode()).hexdigest(),
         'instruction_source': 'synthetic_fixture'} for i in range(100)]}))
    shim = tmp_path / 'shim'
    shim.mkdir()
    (shim / 'sitecustomize.py').write_text('import socket\nsocket.gethostname = lambda: "ZJU3DV-V02"\n')
    codex = shim / 'codex'
    codex.write_text('#!/bin/sh\nprintf "codex-cli 0.165.0\\n"\n')
    codex.chmod(0o755)
    env = {**os.environ, 'PYTHONPATH': str(shim), 'PATH': str(shim) + os.pathsep + os.environ['PATH'],
           'BEHAVIOR_RUNTIME_REPO': str(runtime), 'BEHAVIOR_TASK_MANIFEST': str(catalog),
           'BEHAVIOR_TASK_MANIFEST_SHA256': hashlib.sha256(catalog.read_bytes()).hexdigest(),
           'BEHAVIOR_RUN_ROOT': str(tmp_path / 'runs'), 'BEHAVIOR_SPOOL_ROOT': str(tmp_path / 'spool'),
           'BEHAVIOR_CACHE_ROOT': str(tmp_path / 'cache')}
    keys = tmp_path / 'keys.env'
    keys.write_text('KIMI_API_KEY=synthetic-fixture-key\nQWEN_API_KEY=synthetic-fixture-key\n'
                    'OPENAI_API_KEY=synthetic-fixture-key\n')

    def configure(**changes):
        text = script.read_text()
        for key, value in changes.items():
            text, count = re.subn(r'(?m)^    \[' + re.escape(key) + r'\]=.*$',
                                 lambda match: '    [' + key + ']=' + shlex.quote(str(value)), text)
            assert count == 1, key
        script.write_text(text)

    # The user's editable run settings are not the synthetic test baseline.
    configure(controller_python=sys.executable, env_file=keys, controller_path_prefix=shim,
              api_provider='kimi', model='', task_limit='1', runner_config='', max_agent_steps='',
              gpu_uuid_0='GPU-fixture0', gpu_uuid_1='GPU-fixture1',
              simulator_run_root=tmp_path / 'simulator-runs')

    def run(*args):
        return subprocess.run(['bash', str(script), *args], cwd=repo, env=env,
                              capture_output=True, text=True, timeout=15)
    run.configure = configure
    return run, tmp_path, keys


def test_default_preview_stays_unbounded_and_never_loads_credentials(launcher):
    run, root, keys = launcher
    keys.write_text('exit 37\n')
    result = run('--dry-run')
    assert result.returncode == 0, result.stderr
    preview = json.loads(result.stdout)
    assert preview['manifest_settings']['episode_budget_policy'] == 'unbounded'
    assert 'episode_limits' not in preview['manifest_settings']
    assert [worker['gpu'] for worker in preview['runner']['workers']] == [0, 1]
    assert preview['runner']['max_active_workers'] == 2
    assert preview['runner']['adaptive_host_slot_count'] == 2
    assert preview['launch_argv'][-2:] == ['--limit', '1']
    assert not any((root / name).exists() for name in ('runs', 'cache', 'spool', 'simulator-runs'))


@pytest.mark.parametrize('gpu_ids, expected', [('0', [0]), ('1', [1]), ('0,1', [0, 1]), ('1,0', [1, 0])])
@pytest.mark.parametrize('use_cli', [False, True])
def test_gpu_selection_supports_single_and_shared_queue_workers(launcher, gpu_ids, expected, use_cli):
    run, root, _ = launcher
    if not use_cli:
        run.configure(gpu=gpu_ids)
    result = run('--dry-run', *(['--gpu', gpu_ids] if use_cli else []))
    assert result.returncode == 0, result.stderr
    runner = json.loads(result.stdout)['runner']
    assert [worker['gpu'] for worker in runner['workers']] == expected
    assert len({worker['id'] for worker in runner['workers']}) == len(expected)
    assert not (root / 'runs').exists()


@pytest.mark.parametrize('gpu_ids', ['0,1', '1,0', '1'])
def test_worker_directories_and_sourced_environment_follow_the_gpu(launcher, gpu_ids):
    run, root, _ = launcher
    run.configure(gpu=gpu_ids, cache_root=root / 'cache with spaces', spool_root=root / 'spool with spaces')
    result = run()
    assert result.returncode == 0, result.stderr
    output, = (root / 'runs').iterdir()
    runner = json.loads((output / 'runner.json').read_text())
    workers = runner['workers']
    assert len({worker['expected_gpu_uuid'] for worker in workers}) == len(workers)
    for key in ('simulator_appdata_path', 'simulator_tmpdir'):
        assert len({worker[key] for worker in workers}) == len(workers)
        assert all(Path(worker[key]).is_dir() for worker in workers)
    command = ['bash', '-c', 'set -euo pipefail\nsource "$1"\n'
               'printf "%s\\n" "$OMNIGIBSON_GPU_ID" "$OMNIGIBSON_APPDATA_PATH" "$TMPDIR"',
               'fixture', runner['sim_env']]
    for worker in workers:
        gpu = worker['gpu']
        assert worker['id'] == f'local-gpu{gpu}'
        assert worker['expected_gpu_uuid'] == f'GPU-fixture{gpu}'
        assert Path(worker['simulator_appdata_path']).name == f'gpu{gpu}'
        assert Path(worker['simulator_tmpdir']).name == f'simulator_tmp_gpu{gpu}'
        environment = {**os.environ, 'GAP_BEHAVIOR_GPU_ID': str(gpu)}
        sourced = subprocess.run(command, env=environment, check=True, capture_output=True, text=True, timeout=5)
        assert sourced.stdout.splitlines() == [str(gpu), worker['simulator_appdata_path'], worker['simulator_tmpdir']]
    environment = {key: value for key, value in os.environ.items() if key != 'GAP_BEHAVIOR_GPU_ID'}
    sourced = subprocess.run(command, env=environment, check=True, capture_output=True, text=True, timeout=5)
    assert sourced.stdout.splitlines() == [str(workers[0]['gpu']), workers[0]['simulator_appdata_path'],
                                           workers[0]['simulator_tmpdir']]


@pytest.mark.parametrize('gpu_ids, base_port, valid', [
    ('0,1', '61440', True), ('0,1', '1024', True), ('1', '1023', True),
    ('0,1', '1023', False), ('0,1', '65534', True), ('0', '65535', True),
    ('1', '65535', False), ('0,1', '65535', False),
])
def test_every_selected_gpu_bridge_port_is_validated(launcher, gpu_ids, base_port, valid):
    run, root, _ = launcher
    result = run('--dry-run', '--gpu', gpu_ids, '--base-port', base_port)
    assert (result.returncode == 0) is valid, result.stderr
    if valid:
        runner = json.loads(result.stdout)['runner']
        assert [runner['base_port'] + worker['gpu'] for worker in runner['workers']] == [
            int(base_port) + int(gpu) for gpu in gpu_ids.split(',')]
    assert not (root / 'runs').exists()


def test_run_evidence_and_private_client_state_have_explicit_output_roots(launcher):
    run, root, _ = launcher
    result = run()
    assert result.returncode == 0, result.stderr
    batch, = (root / 'runs').iterdir()
    runner = json.loads((batch / 'runner.json').read_text())
    assert runner['simulator_run_root'] == str(root / 'simulator-runs')
    assert Path(runner['simulator_run_root']).is_dir()
    assert runner['client_state_root'] == str(Path(runner['supervisor_spool_dir']) / 'client_state')
    assert Path(runner['client_state_root']).is_dir()
    assert runner['isolate_client_storage'] is True


@pytest.mark.parametrize('args, expected', [
    (['--max-agent-steps', '50'], {'max_agent_steps': 50}),
    (['--max-sim-steps', '20000'], {'max_sim_steps': 20000}),
    (['--episode-timeout-seconds', '.5'], {'timeout_seconds': .5}),
    (['--max-agent-steps', '50', '--max-sim-steps', '20000', '--episode-timeout-seconds', '1800'],
     {'max_agent_steps': 50, 'max_sim_steps': 20000, 'timeout_seconds': 1800}),
])
def test_each_optional_limit_is_frozen_in_preview(launcher, args, expected):
    run, root, _ = launcher
    result = run('--dry-run', *args)
    assert result.returncode == 0, result.stderr
    manifest = json.loads(result.stdout)['manifest_settings']
    assert manifest['episode_budget_policy'] == 'configured_limits'
    assert manifest['episode_limits'] == {key: expected.get(key)
                                          for key in ('max_agent_steps', 'max_sim_steps', 'timeout_seconds')}
    assert manifest['model_timeout_seconds'] == expected.get('timeout_seconds')
    assert not (root / 'runs').exists()


def test_json_limits_allow_null_and_cli_overrides(launcher):
    run, root, _ = launcher
    budget = root / 'budget.json'
    budget.write_text(json.dumps({'max_agent_steps': 10, 'max_sim_steps': None, 'timeout_seconds': 60}))
    result = run('--dry-run', '--budget-config', str(budget), '--max-agent-steps', '20')
    assert result.returncode == 0, result.stderr
    limits = json.loads(result.stdout)['manifest_settings']['episode_limits']
    assert limits == {'max_agent_steps': 20, 'max_sim_steps': None, 'timeout_seconds': 60}


@pytest.mark.parametrize('args', [
    ['--max-agent-steps', '0'], ['--max-sim-steps', '-1'], ['--max-agent-steps', '1.5'],
    ['--episode-timeout-seconds', '0'], ['--episode-timeout-seconds', 'nan'],
    ['--episode-timeout-seconds', 'inf'], ['--config', '/unused', '--max-agent-steps', '10'],
    ['--config', '/unused', '--gpu', '0,1'],
])
def test_invalid_or_resume_override_creates_no_batch(launcher, args):
    run, root, _ = launcher
    result = run('--dry-run', *args)
    assert result.returncode != 0
    assert not (root / 'runs').exists() and not (root / 'spool').exists()


def test_new_batch_persists_limits_and_resume_retains_frozen_manifest(launcher):
    run, root, _ = launcher
    output = root / 'batch'
    result = run('--batch-dir', str(output), '--max-agent-steps', '5', '--episode-timeout-seconds', '30')
    assert result.returncode == 0, result.stderr
    assert 'SYNTHETIC_RUNNER_ONLY' in result.stdout
    frozen = (output / 'manifest.json').read_bytes()
    manifest = json.loads(frozen)
    assert manifest['episode_limits'] == {'max_agent_steps': 5, 'max_sim_steps': None, 'timeout_seconds': 30}
    result = run('--config', str(output / 'runner.json'), '--dry-run', '--all')
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['manifest_settings']['episode_limits'] == manifest['episode_limits']
    assert (output / 'manifest.json').read_bytes() == frozen
    assert b'synthetic-fixture-key' not in frozen


@pytest.mark.parametrize(('identity', 'canonical', 'model', 'key'), [
    ('kimi', 'kimi', 'kimi-k3.1-pro', 'KIMI_API_KEY'),
    ('qwen', 'qwen', 'qwen4-max-preview', 'QWEN_API_KEY'),
    ('gpt', 'openai', 'gpt-6.1-sol', 'OPENAI_API_KEY'),
    ('openai', 'openai', 'gpt-6.1-sol', 'OPENAI_API_KEY'),
])
def test_edit_top_config_then_launch_without_arguments(launcher, identity, canonical, model, key):
    run, root, _ = launcher
    run.configure(api_provider=identity, task_limit='all', gpu='1', max_agent_steps='7',
                  max_sim_steps='200', episode_timeout_seconds='30',
                  **{'runner.startup_timeout_seconds': '300', 'runner.memory_budget_gib': '24'})
    result = run()
    assert result.returncode == 0, result.stderr
    assert 'SYNTHETIC_RUNNER_ONLY' in result.stdout
    output, = (root / 'runs').iterdir()
    manifest = json.loads((output / 'manifest.json').read_text())
    runner = json.loads((output / 'runner.json').read_text())
    assert manifest['api_provider'] == canonical and manifest['model'] == model
    assert manifest['model_reasoning_effort'] == 'low'
    assert manifest['episode_limits'] == {'max_agent_steps': 7, 'max_sim_steps': 200, 'timeout_seconds': 30}
    assert manifest['startup_timeout_seconds'] == runner['startup_timeout_seconds'] == 300
    assert runner['required_controller_env'] == [key] and runner['workers'][0]['gpu'] == 1
    assert runner['memory_budget_gib'] == 24 and runner['export_spectator_video'] is True
    assert runner['sim_python'] == str(root / 'runtime/operations/runtime_local/.venv/bin/python')
    assert manifest['comparison_arm'] == canonical + '_api'
    assert all(t['run_id'].startswith('mas_' + canonical + '_') for t in manifest['tasks'])
    assert (output / (canonical + '.toml')).is_file()
    preparation = json.loads((output / 'preparation.json').read_text())
    assert len(preparation['launcher_sha256']) == 2
    assert 'synthetic-fixture-key' not in result.stdout
    assert 'synthetic-fixture-key' not in (output / 'runner.json').read_text()


def test_top_preview_and_cli_overrides_use_the_same_settings(launcher):
    run, _, keys = launcher
    keys.write_text('exit 37\n')
    run.configure(api_provider='qwen', task_limit='all', max_agent_steps='8', dry_run='true')
    result = run('--provider', 'gpt', '--limit', '3')
    assert result.returncode == 0, result.stderr
    preview = json.loads(result.stdout)
    assert preview['manifest_settings']['api_provider'] == 'openai'
    assert preview['manifest_settings']['episode_limits']['max_agent_steps'] == 8
    assert preview['launch_argv'][-2:] == ['--limit', '3']


@pytest.mark.parametrize('frozen_gpus, new_gpus', [('0', '0,1'), ('0,1', '1')])
def test_top_resume_ignores_new_batch_model_gpu_and_budget_settings(launcher, frozen_gpus, new_gpus):
    run, root, _ = launcher
    run.configure(api_provider='gpt', gpu=frozen_gpus)
    assert run().returncode == 0
    output, = (root / 'runs').iterdir()
    frozen = (output / 'manifest.json').read_bytes()
    frozen_runner = (output / 'runner.json').read_bytes()
    records = output / 'records'
    records.mkdir()
    saved_result = records / 'completed.json'
    saved_result.write_text(json.dumps({'status': 'passed', 'task_success': True}))
    frozen_result = saved_result.read_bytes()
    run.configure(runner_config=output / 'runner.json', api_provider='qwen', gpu=new_gpus,
                  max_agent_steps='2', dry_run='true')
    result = run()
    assert result.returncode == 0, result.stderr
    preview = json.loads(result.stdout)
    assert preview['manifest_settings']['api_provider'] == 'openai'
    assert preview['manifest_settings']['episode_budget_policy'] == 'unbounded'
    assert preview['runner'] == json.loads(frozen_runner)
    assert preview['files_to_create'] == []
    assert (output / 'manifest.json').read_bytes() == frozen
    assert (output / 'runner.json').read_bytes() == frozen_runner
    assert saved_result.read_bytes() == frozen_result


def test_provider_customizations_are_frozen_without_credentials(launcher):
    run, root, keys = launcher
    keys.write_text('CUSTOM_KIMI_KEY=synthetic-custom-key\n')
    run.configure(base_url='https://fixture.invalid/v1/', env_key='CUSTOM_KIMI_KEY', reasoning_effort='high',
                  request_max_retries='2', stream_max_retries='3', stream_idle_timeout_ms='200000')
    result = run()
    assert result.returncode == 0, result.stderr
    output, = (root / 'runs').iterdir()
    manifest = json.loads((output / 'manifest.json').read_text())
    runner = json.loads((output / 'runner.json').read_text())
    assert manifest['model_reasoning_effort'] == 'high'
    assert runner['required_controller_env'] == ['CUSTOM_KIMI_KEY']
    import tomllib
    settings = tomllib.loads((output / 'kimi.toml').read_text())
    assert settings['base_url'] == 'https://fixture.invalid/v1'
    assert settings['request_max_retries'] == 2 and settings['stream_max_retries'] == 3
    assert settings['stream_idle_timeout_ms'] == 200000
    assert 'synthetic-custom-key' not in json.dumps(manifest)


@pytest.mark.parametrize('changes', [
    {'api_provider': 'unsupported'}, {'api_provider': 'kimi', 'model': 'wrong-model'},
    {'api_provider': 'qwen', 'reasoning_effort': 'max'}, {'gpu': '2'}, {'task_limit': '0'},
    {'gpu': ''}, {'gpu': '0,0'}, {'gpu': '0,1,0'}, {'gpu': '0,2'}, {'gpu': '0,'}, {'gpu': ',1'},
    {'max_agent_steps': '-1'}, {'max_sim_steps': '0'}, {'episode_timeout_seconds': 'nan'},
    {'base_url': 'https://secret@fixture.invalid/v1'}, {'request_max_retries': '-1'},
    {'runner.startup_timeout_seconds': 'not-a-number'}, {'runner.native_fault_capture': 'False'},
    {'runner.max_active_workers': '0'},
])
def test_invalid_top_config_fails_without_creating_a_batch(launcher, changes):
    run, root, _ = launcher
    run.configure(dry_run='true', **changes)
    result = run()
    assert result.returncode != 0
    assert not (root / 'runs').exists()
    assert 'secret@' not in result.stderr
