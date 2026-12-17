"""Provider-neutral preparation for the configuration-first BEHAVIOR shell launcher.

All site/model defaults live at the beginning of run_behavior100_kimi.sh.
This helper validates, freezes and launches them; importing it starts nothing.
"""
import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import uuid
from zoneinfo import ZoneInfo

from manipulation_agent.batch_lifecycle import validate_manifest_coverage
from manipulation_agent.episode_limits import LIMIT_KEYS, validate_episode_limits
from manipulation_agent.providers import SPECS, require_codex_version, resolve_provider
from manipulation_agent.providers.base import validate_settings
from manipulation_agent.deadline import FINISH_GRACE_SECONDS
from manipulation_agent.providers.batch import resolve_manifest_provider


RUNNER_BOOLEANS = {
    'simulator_gpu_memory_admission', 'adaptive_memory_admission', 'isolate_client_storage',
    'stop_on_infrastructure_failure', 'export_spectator_video', 'native_fault_capture',
}
RUNNER_INTEGERS = {'adaptive_host_slot_count', 'max_active_workers', 'archive_workers', 'max_pending_archives'}
RUNNER_NUMBERS = {
    'minimum_free_gpu_mib', 'memory_budget_gib', 'startup_memory_gib', 'host_slot_memory_gib',
    'resource_poll_seconds', 'startup_timeout_seconds', 'cleanup_grace_seconds', 'cleanup_retry_seconds',
    'worker_yield_seconds', 'publication_retry_seconds', 'publication_flush_seconds', 'asset_preflight_timeout_seconds',
}
RUNNER_STRINGS = {'simulator_memory_max', 'memory_admission_profile'}


def runner_options(config):
    """Type-check editable shell values before any batch is created."""
    result = {}
    for name, raw in config.items():
        if not name.startswith('runner.'):
            continue
        key = name.removeprefix('runner.')
        if key not in RUNNER_BOOLEANS | RUNNER_INTEGERS | RUNNER_NUMBERS | RUNNER_STRINGS:
            raise ValueError('Unsupported runner setting: ' + key)
        if key in RUNNER_STRINGS:
            if not raw:
                raise ValueError(key + ' must not be empty')
            value = raw
        elif key in RUNNER_BOOLEANS:
            value = boolean(raw)
        elif key in RUNNER_INTEGERS:
            value = positive_integer(raw, key)
        else:
            try:
                value = json.loads(raw)
            except ValueError:
                raise ValueError(key + ' must be a finite number') from None
            allow_zero = key in {'minimum_free_gpu_mib', 'worker_yield_seconds', 'publication_flush_seconds'}
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or value < 0 or (not allow_zero and value == 0)):
                raise ValueError(key + ' must be a positive finite number' + (' or zero' if allow_zero else ''))
        result[key] = value
    return result



def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def source_info(path):
    def git(*args):
        return subprocess.run(['git', '--no-optional-locks', '-C', str(path), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    content = hashlib.sha256()
    for file in sorted((path / 'src').rglob('*.py')):
        content.update(str(file.relative_to(path)).encode())
        content.update(file.read_bytes())
    return {'path': str(path), 'commit': git('rev-parse', 'HEAD'),
            'tree': git('rev-parse', 'HEAD^{tree}'),
            'source_sha256': content.hexdigest(),
            'dirty': bool(git('status', '--porcelain'))}


def check_provider(provider):
    if provider is None or provider.id not in SPECS or provider.wire_api != 'responses':
        raise ValueError('This launcher requires a supported API provider with native Responses')


def boolean(value):
    if value not in {'true', 'false'}:
        raise ValueError('Boolean launcher settings must be true or false')
    return value == 'true'


def positive_integer(value, name):
    if not re.fullmatch(r'[1-9][0-9]*', value):
        raise ValueError(name + ' must be a positive integer')
    return int(value)


def selected_gpus(value):
    devices = [part.strip() for part in value.split(',')]
    if any(device not in {'0', '1'} for device in devices):
        raise ValueError('gpu must be 0, 1 or a comma-separated list of these GPUs')
    if len(set(devices)) != len(devices):
        raise ValueError('gpu selection must not contain duplicates')
    return [int(device) for device in devices]


def selected_provider(config, *, require_credentials):
    identity = config['api_provider']
    if identity == 'gpt':
        identity = 'openai'
    if identity not in SPECS:
        raise ValueError('api_provider must be kimi, qwen, gpt or openai')
    prefix = 'preset.' + identity + '.'
    provider = resolve_provider(api_provider=identity,
        model=config['model'] or config[prefix + 'model'],
        reasoning_effort=config['reasoning_effort'], require_credentials=False)
    settings = {key: config[key] or config[prefix + key] for key in ('base_url', 'env_key')}
    for key in ('request_max_retries', 'stream_max_retries', 'stream_idle_timeout_ms'):
        if config[key]:
            raw = config[key]
            if not re.fullmatch(r'0|[1-9][0-9]*', raw):
                raise ValueError(key + ' must be a nonnegative integer or empty')
            settings[key] = int(raw)
    validate_settings(settings)
    settings['base_url'] = settings['base_url'].rstrip('/')
    if not settings['env_key']:
        raise ValueError('The selected provider requires a credential environment name')
    provider = replace(provider, **settings)
    if require_credentials:
        provider.check_credentials()
    check_provider(provider)
    return provider


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setting', nargs=2, action='append', required=True,
                        metavar=('NAME', 'VALUE'))
    config = dict(parser.parse_args(argv).setting)
    repo = Path(__file__).resolve().parents[1]
    dry_run = boolean(config['dry_run'])
    config_arg = config['runner_config']
    limit_arg = config['task_limit']
    limit_arg = '' if limit_arg == 'all' else str(positive_integer(limit_arg, 'task_limit'))
    source = source_info(repo)
    outputs = {}
    if config_arg:
        runner_path = Path(config_arg).expanduser().resolve()
        runner = json.loads(runner_path.read_text())
        batch = Path(runner['batch']).resolve()
        manifest = json.loads((batch / 'manifest.json').read_text())
        workers = runner.get('workers') or [{}]
        for worker in workers:
            provider = resolve_manifest_provider(
                manifest, {**runner, **worker}, require_credentials=not dry_run)
            check_provider(provider)
        preparation = None
    else:
        runtime_arg, task_arg = config['runtime_repo'], config['task_manifest']
        task_sha = config['task_manifest_sha256']
        runs_arg, spool_arg, cache_arg = config['run_root'], config['spool_root'], config['cache_root']
        batch_arg, budget_arg = config['batch_dir'], config['budget_config']
        agent_steps_arg, sim_steps_arg = config['max_agent_steps'], config['max_sim_steps']
        timeout_arg = config['episode_timeout_seconds']
        gpus = selected_gpus(config['gpu'])
        base_port = positive_integer(config['base_port'], 'base_port')
        limits = {}
        budget_source = None
        if budget_arg:
            budget_path = Path(budget_arg).expanduser().resolve()
            budget_bytes = budget_path.read_bytes()
            limits = json.loads(budget_bytes)
            if not isinstance(limits, dict) or set(limits) - set(LIMIT_KEYS):
                raise ValueError('Budget JSON accepts only max_agent_steps, max_sim_steps and timeout_seconds')
            budget_source = {'path': str(budget_path), 'sha256': digest(budget_bytes)}
        if agent_steps_arg:
            limits['max_agent_steps'] = positive_integer(agent_steps_arg, 'max_agent_steps')
        if sim_steps_arg:
            limits['max_sim_steps'] = positive_integer(sim_steps_arg, 'max_sim_steps')
        if timeout_arg:
            limits['timeout_seconds'] = float(timeout_arg)
        episode_limits = validate_episode_limits(limits) if budget_arg or limits else None
        if socket.gethostname() != config['required_host']:
            raise ValueError('The configured local preset requires host ' + config['required_host'])
        if any(not 1024 <= base_port + gpu <= 65535 for gpu in gpus):
            raise ValueError('Bridge port must be in 1024..65535')
        runtime_repo = Path(runtime_arg).expanduser().resolve()
        runtime = Path(config['data_root']).expanduser().resolve()
        # Preserve the venv entrypoint: resolving its executable symlink can
        # select the base interpreter and lose the installed simulator packages.
        sim_python = Path(os.path.abspath(Path(config['sim_python']).expanduser()))
        env_source = Path(config['sim_env_source']).expanduser().resolve()
        transport_source = Path(config['transport_source']).expanduser().resolve()
        if not sim_python.is_file() or not os.access(sim_python, os.X_OK):
            raise ValueError('Installed simulator Python unavailable: ' + str(sim_python))
        task_path = Path(task_arg).expanduser().resolve()
        task_bytes = task_path.read_bytes()
        if digest(task_bytes) != task_sha:
            raise ValueError('Pinned task manifest SHA256 mismatch; no batch created')
        catalog = json.loads(task_bytes)
        if len(catalog['tasks']) != 100:
            raise ValueError('The local preset requires the pinned 100-task catalog')
        provider = selected_provider(config, require_credentials=not dry_run)
        tag = datetime.now(ZoneInfo(config['timezone'])).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
        batch_name = re.sub(r'[^A-Za-z0-9_-]', '_', provider.model) + '_' + tag
        batch = (Path(batch_arg).expanduser() if batch_arg else
                 Path(runs_arg).expanduser() / batch_name).resolve()
        if batch.exists():
            raise ValueError('New batch directory already exists; use --config to continue it')
        if batch.is_relative_to(repo):
            raise ValueError('Keep generated batch files outside the source checkout')
        runner_path = batch / 'runner.json'
        spool = Path(spool_arg).expanduser().resolve() / (provider.id + '_' + tag)
        simulator_runs = Path(config.get('simulator_run_root') or str(runtime / 'runs')).expanduser().resolve()
        appdata_root = Path(cache_arg).expanduser().resolve() / (provider.id + '_' + tag)
        workers = [{
            'id': 'local-gpu' + str(gpu), 'gpu': gpu,
            'expected_gpu_uuid': config['gpu_uuid_' + str(gpu)],
            'simulator_appdata_path': str(appdata_root / ('gpu' + str(gpu))),
            'simulator_tmpdir': str(spool / ('simulator_tmp_gpu' + str(gpu))),
        } for gpu in gpus]
        fields = ('index', 'task', 'name', 'scene', 'instance', 'seed', 'split',
                  'instruction', 'instruction_sha256', 'instruction_source', 'bddl_sha256',
                  'goal_predicates_offline_only', 'candidate_capabilities_offline_only',
                  'asset_sha256', 'task_instructions_changed', 'instruction_correction',
                  'instruction_override_record', 'original_instruction',
                  'original_instruction_sha256', 'original_instruction_source')
        tasks = []
        for original in catalog['tasks']:
            row = {key: original[key] for key in fields if key in original}
            if digest(row['instruction'].encode()) != row['instruction_sha256']:
                raise ValueError('Task instruction hash mismatch: ' + row['task'])
            if row['instance'] != 301 or row['seed'] != 0:
                raise ValueError('Unexpected public task instance or seed')
            row.update(run_id=f'mas_{provider.id}_{tag}_{row["index"]:03d}_{row["task"]}_i301_s0_r1',
                       status='planned', stage='queued', attempt=1)
            tasks.append(row)
        validate_manifest_coverage(tasks, 100)
        provider_path = batch / (provider.id + '.toml')
        runner_settings = runner_options(config)
        profile, goal_skill = config['agent_profile'], config['goal_skill']
        if profile not in {'minimal', 'skills'} or goal_skill not in {'hierarchical', 'none'}:
            raise ValueError('Invalid agent_profile or goal_skill')
        require_notes = boolean(config['require_task_notes'])
        if require_notes and profile != 'skills':
            raise ValueError('require_task_notes needs the skills profile')
        manifest = {
            'schema_version': 1, 'benchmark': 'BEHAVIOR Challenge 2026',
            'protocol': 'RGB four fixed cameras + ideal executor; one public instance per task',
            'official_submission_eligible': False, 'historical_results_imported': False,
            'standalone_batch': True, 'comparison_arm': provider.id + '_api',
            'official_catalog_sha256': catalog['official_catalog_sha256'],
            'task_source': {'manifest': str(task_path), 'sha256': task_sha},
            'instruction_mode': catalog.get('instruction_mode', 'existing'),
            'instruction_counts': dict(Counter(t['instruction_source'] for t in tasks)),
            'api_provider': provider.id, 'provider_config': str(provider_path),
            'controller_client': 'codex_cli', 'model': provider.model,
            'model_reasoning_effort': provider.reasoning_effort, 'model_authentication': 'environment_api_key',
            'subscription_auth': False, 'agent_profile': profile,
            'goal_skill': goal_skill, 'require_task_notes': require_notes,
            'observation_protocol': 'initialize_then_action_return_v1',
            'actuator_mode': 'original_ideal', 'demo_motion': False,
            'episode_budget_policy': 'unbounded' if episode_limits is None else 'configured_limits',
            'max_agent_steps': episode_limits['max_agent_steps'] if episode_limits else None,
            'model_timeout_seconds': episode_limits['timeout_seconds'] if episode_limits else None,
            'simulator_runtime_max_seconds': None,
            # Required legacy CLI values are inactive under --unbounded-episode.
            'max_actions': positive_integer(config['legacy_max_actions'], 'legacy_max_actions'),
            'max_sim_steps': positive_integer(config['legacy_max_sim_steps'], 'legacy_max_sim_steps'),
            'legacy_budget_fields_scope': 'unmanaged_probe_compatibility_not_active_batch_limits',
            'startup_timeout_seconds': runner_settings['startup_timeout_seconds'],
            'post_budget_finish_grace_seconds': FINISH_GRACE_SECONDS,
            'source_path': str(repo), 'source_commit': source['commit'], 'source_tree': source['tree'],
            'source_sha256': source['source_sha256'],
            'source_freeze_status': 'working_tree_dirty' if source['dirty'] else 'clean_git_commit',
            'result_policy': 'official_task_evaluator_only_20261022', 'tasks': tasks,
        }
        if episode_limits is not None:
            manifest['episode_limits'] = episode_limits
            manifest['legacy_budget_fields_scope'] = 'episode_limits_are_authoritative_legacy_cli_fields_inactive'
        controller_path = os.pathsep.join(dict.fromkeys([
            *config['controller_path_prefix'].split(os.pathsep), str(Path(sys.executable).parent),
            *os.environ.get('PATH', '/usr/local/bin:/usr/bin:/bin').split(os.pathsep)]))
        runner = {
            **runner_settings,
            'batch': str(batch), 'reports': str(Path(config['reports_dir']).expanduser().resolve()) if config['reports_dir'] else str(batch / 'reports'),
            'source_path': str(repo), 'source_commit': source['commit'],
            'batch_tag': provider.id + '-' + tag, 'supervisor_spool_dir': str(spool),
            'ssh': [sys.executable, str(batch / 'local_worker_transport.py'),
                    '--env', str(batch / 'simulator_env.sh'), config['worker_host']],
            'data_root': str(runtime), 'sim_python': str(sim_python),
            'simulator_run_root': str(simulator_runs), 'client_state_root': str(spool / 'client_state'),
            'sim_env': str(batch / 'simulator_env.sh'),
            'provider_config': str(provider_path), 'required_controller_env': [provider.env_key],
            'controller_path': controller_path, 'base_port': base_port,
            'workers': workers,
            'host_worker_memory_budget_gib': {config['worker_host']: json.loads(config['host_worker_memory_budget_gib'])},
            'shared_lease_dir': str(Path(config['shared_lease_dir']).expanduser().resolve()),
            'simulator_env': {key.removeprefix('simulator_env.'): value for key, value in config.items()
                              if key.startswith('simulator_env.')},
            'expected_task_count': len(tasks),
        }
        env_bytes = env_source.read_bytes()
        env_lines = env_bytes.decode().splitlines(keepends=True)
        if sum(line.startswith('mas_local_repo=') for line in env_lines) != 1:
            raise ValueError('Installed simulator environment has an unexpected layout')
        env_text = ''.join('mas_local_repo=' + shlex.quote(str(runtime_repo)) + '\n'
                           if line.startswith('mas_local_repo=') else line for line in env_lines)
        env_text += ('\nexport OMNIGIBSON_GPU_ID="${GAP_BEHAVIOR_GPU_ID:-' + str(gpus[0]) + '}"\n'
                     'export OMNIGIBSON_APPDATA_PATH=' + shlex.quote(str(appdata_root)) + '/gpu"$OMNIGIBSON_GPU_ID"\n'
                     'export TMPDIR=' + shlex.quote(str(spool)) + '/simulator_tmp_gpu"$OMNIGIBSON_GPU_ID"\n')
        transport_bytes = transport_source.read_bytes()
        if config['worker_host'].encode() not in transport_bytes or b'--env' not in transport_bytes:
            raise ValueError('Installed local transport does not support this host/environment')
        settings = {'provider': provider.id, 'model': provider.model, 'reasoning_effort': provider.reasoning_effort,
                    'base_url': provider.base_url, 'env_key': provider.env_key}
        for key in ('request_max_retries', 'stream_max_retries', 'stream_idle_timeout_ms'):
            if getattr(provider, key) is not None:
                settings[key] = getattr(provider, key)
        outputs = {
            'runner.json': encode(runner), 'manifest.json': encode(manifest),
            provider_path.name: ''.join(key + ' = ' + json.dumps(value) + '\n' for key, value in settings.items()),
            'simulator_env.sh': env_text, 'local_worker_transport.py': transport_bytes.decode(),
        }
        preparation = {
            'created_at': datetime.now(timezone.utc).isoformat(), 'source': source,
            'validation_level': 'configuration_only_no_simulator_started',
            'host': socket.gethostname(), 'controller_python': sys.executable,
            'task_source': manifest['task_source'], 'provider': provider.public_record(),
            'episode_budget_source': budget_source,
            'launcher_sha256': {name: digest((repo / 'scripts' / name).read_bytes())
                                for name in ('run_behavior100_kimi.sh', 'launch_behavior100_api.py')},
            'runtime_helpers': {str(env_source): digest(env_bytes),
                                str(transport_source): digest(transport_bytes)},
            'generated_sha256': {name: digest(text.encode()) for name, text in outputs.items()},
            'simulator_started': False, 'task_success': None,
        }

    executor = Path(runner.get('source_path', repo)).resolve()
    sources = [source] if executor == repo else [source, source_info(executor)]
    runner_args = ['--config', str(runner_path)]
    if boolean(config['console_progress']):
        runner_args.append('--console-progress')
    if limit_arg:
        runner_args += ['--limit', limit_arg]
    if dry_run:
        print(encode({'mode': 'read_only_preview', 'source': sources, 'runner': runner,
                      'provider': provider.public_record(),
                      'manifest_settings': {k: v for k, v in manifest.items() if k != 'tasks'},
                      'task_count': len(manifest['tasks']), 'first_task': manifest['tasks'][0],
                      'files_to_create': list(outputs) + (['preparation.json', 'journal.md']
                                                        if preparation is not None else []),
                      'launch_argv': [sys.executable, str(repo / 'scripts/run_behavior100.py'), *runner_args]}), end='')
        return
    if runner.get('source_commit') and runner['source_commit'] != sources[-1]['commit']:
        raise ValueError('Frozen executor commit mismatch')
    codex = shutil.which('codex', path=runner.get('controller_path'))
    if not codex:
        raise ValueError('Codex executable unavailable; no batch created')
    version = subprocess.run([codex, '--version'], check=True, capture_output=True, text=True, timeout=20)
    require_codex_version(version.stdout)

    if preparation is not None:
        # Exclusive creation prevents overwriting any existing batch or attempt.
        batch.mkdir(parents=True, exist_ok=False)
        for name, text in outputs.items():
            with (batch / name).open('x') as stream:
                stream.write(text)
        runtime_directories = [spool, simulator_runs, spool / 'client_state']
        for worker in workers:
            runtime_directories.extend(Path(worker[key]) for key in ('simulator_appdata_path', 'simulator_tmpdir'))
        for folder in runtime_directories:
            folder.mkdir(parents=True, exist_ok=True)
        with (batch / 'preparation.json').open('x') as stream:
            stream.write(encode(preparation))
        with (batch / 'journal.md').open('x') as stream:
            stream.write('# BEHAVIOR API batch: ' + provider.id + '\n\n- Generated by run_behavior100_kimi.sh.\n'
                         '- New attempts; task identities and instructions preserved.\n'
                         '- Configuration prepared; task results are recorded separately.\n')
    print(provider.id + ' batch: ' + str(batch), flush=True)
    print('Runner: ' + str(runner_path), flush=True)
    os.execv(sys.executable, [sys.executable, str(repo / 'scripts/run_behavior100.py'), *runner_args])


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as exc:
        sys.exit('BEHAVIOR API launcher failed: ' + str(exc))
