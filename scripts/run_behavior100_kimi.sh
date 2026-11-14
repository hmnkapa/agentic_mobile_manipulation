#!/usr/bin/env bash
# Local ZJU3DV-V02 preset. Configuration files are generated only when launched.
set +x
set -euo pipefail

# Installed simulator/task data are inputs; all new batch output stays separate.
behavior_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
behavior_user="${USER:-$(id -un)}"
runtime_repo="${BEHAVIOR_RUNTIME_REPO:-$HOME/agentic_mobile_manipulation}"
task_source="${BEHAVIOR_TASK_MANIFEST:-$runtime_repo/operations/qwen_local_runtime/manifest.json}"
task_source_sha="${BEHAVIOR_TASK_MANIFEST_SHA256:-47280fd3b14631e4d2ec2874fb2e6c195b6111aafa033a64207c421025c91598}"
run_root="${BEHAVIOR_RUN_ROOT:-/mnt/nas/home--${behavior_user}/behavior_api_runs}"
spool_root="${BEHAVIOR_SPOOL_ROOT:-/mnt/data/home/${behavior_user}/behavior_api_spool}"
cache_root="${BEHAVIOR_CACHE_ROOT:-/mnt/nas/home--${behavior_user}/simulator_cache}"
python_bin="${BEHAVIOR_PYTHON:-$runtime_repo/.venv/bin/python}"
keys_file="${XDG_CONFIG_HOME:-$HOME/.config}/agentic_mobile_manipulation/api-keys.env"
keys_explicit=false
runner_config=""
batch_dir=""
gpu=0
base_port=61440
new_batch_options=false
task_limit=1
task_selection=""
dry_run=false

usage() {
    cat <<'HELP'
Usage:
  bash scripts/run_behavior100_kimi.sh
  bash scripts/run_behavior100_kimi.sh --dry-run
  bash scripts/run_behavior100_kimi.sh --config /existing/batch/runner.json --all

No JSON configuration arguments are needed for a new batch. The local preset
generates runner.json, manifest.json and a nonsecret Kimi TOML, then invokes
run_behavior100.py with kimi-k3.1-pro / low, skills and unbounded episodes.
Default: one pending task, GPU 0, on ZJU3DV-V02. --limit counts tasks, not actions.

Options:
  --batch-dir DIR  New output directory (default: a unique directory under
                  /mnt/nas/home--$USER/behavior_api_runs). Existing paths are refused.
  --gpu 0|1       Local GPU for a new batch (default: 0).
  --base-port N   New batch's bridge base port (default: 61440; GPU index is added).
  --config FILE   Continue an existing Kimi batch using its frozen configuration.
                  Cannot be combined with --batch-dir, --gpu or --base-port.
  --python FILE   Controller Python (default: ~/agentic_mobile_manipulation/.venv/bin/python).
  --env-file FILE Credential environment file (default:
                  ~/.config/agentic_mobile_manipulation/api-keys.env;
                  XDG_CONFIG_HOME is respected). Exported keys also work.
  --limit N       Run N pending tasks (default: 1).
  --all           Run all pending tasks; mutually exclusive with --limit.
  --dry-run       Print the proposed configuration without creating files,
                  loading credentials, calling APIs or starting any task.
  -h, --help      Show help without loading credentials or creating anything.

The installed, SHA256-pinned task manifest supplies only task identities,
instructions and asset provenance. Old run IDs, outcomes and provider settings
are not imported. Missing inputs fail explicitly. Credentials stay in KIMI_API_KEY.
New batches use https://api.moonshot.cn/v1 and native Responses.
Source commit, dirty state and content hash are recorded; local edits are allowed.
Explicit source_commit settings remain enforced. Initialization/cleanup watchdogs
remain separate from the unbounded episode policy.

Optional path overrides: BEHAVIOR_RUNTIME_REPO, BEHAVIOR_TASK_MANIFEST,
BEHAVIOR_TASK_MANIFEST_SHA256, BEHAVIOR_RUN_ROOT, BEHAVIOR_SPOOL_ROOT,
BEHAVIOR_CACHE_ROOT and BEHAVIOR_PYTHON.
HELP
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 2
}

while (($#)); do
    case "$1" in
        --config|--batch-dir|--gpu|--base-port|--python|--env-file|--limit)
            (($# >= 2)) || fail "$1 requires a value"
            [[ -n "$2" && "$2" != --* ]] || fail "$1 requires a value"
            case "$1" in
                --config) runner_config="$2" ;;
                --batch-dir) batch_dir="$2"; new_batch_options=true ;;
                --gpu)
                    [[ "$2" =~ ^[01]$ ]] || fail "--gpu must be 0 or 1"
                    gpu="$2"; new_batch_options=true ;;
                --base-port)
                    [[ "$2" =~ ^[1-9][0-9]{3,4}$ ]] || fail "Invalid --base-port"
                    base_port="$2"; new_batch_options=true ;;
                --python) python_bin="$2" ;;
                --env-file) keys_file="$2"; keys_explicit=true ;;
                --limit)
                    [[ "$task_selection" != all ]] || fail "--limit and --all are mutually exclusive"
                    [[ "$2" =~ ^[1-9][0-9]*$ ]] || fail "--limit must be a positive integer"
                    task_limit="$2"; task_selection=limit ;;
            esac
            shift 2 ;;
        --all)
            [[ "$task_selection" != limit ]] || fail "--limit and --all are mutually exclusive"
            task_selection=all; task_limit=""; shift ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option (see --help)" ;;
    esac
done

if [[ -n "$runner_config" ]] && "$new_batch_options"; then
    fail "--config cannot be combined with new-batch options"
fi
command -v "$python_bin" >/dev/null 2>&1 || fail "Python unavailable; supply --python"
export PYTHONPATH="$behavior_repo/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

if ! "$dry_run"; then
    if [[ -f "$keys_file" && -r "$keys_file" ]]; then
        set -a
        source "$keys_file"
        set +a
    elif "$keys_explicit"; then
        fail "Cannot read the requested credential environment file"
    fi
fi

# This program builds JSON in memory first. No Batch constructor, simulator or
# model process is entered until read-only checks pass and --dry-run is excluded.
exec "$python_bin" -B - "$behavior_repo" "$runtime_repo" "$task_source" \
    "$task_source_sha" "$run_root" "$spool_root" "$cache_root" "$runner_config" \
    "$batch_dir" "$gpu" "$base_port" "$task_limit" "$dry_run" <<'PY'
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import uuid
from zoneinfo import ZoneInfo

from manipulation_agent.batch_lifecycle import validate_manifest_coverage
from manipulation_agent.providers import require_codex_version, resolve_provider
from manipulation_agent.providers.batch import resolve_manifest_provider

(repo_arg, runtime_arg, task_arg, task_sha, runs_arg, spool_arg, cache_arg,
 config_arg, batch_arg, gpu_arg, port_arg, limit_arg, dry_arg) = sys.argv[1:]
repo = Path(repo_arg).resolve()
dry_run = dry_arg == 'true'
gpu, base_port = int(gpu_arg), int(port_arg)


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
    if provider is None or provider.id != 'kimi' or provider.model != 'kimi-k3.1-pro':
        raise ValueError('This launcher requires the Kimi API and kimi-k3.1-pro')
    if provider.reasoning_effort != 'low' or provider.wire_api != 'responses':
        raise ValueError('This launcher requires low reasoning and native Responses')


def main():
    source = source_info(repo)
    outputs = {}
    if config_arg:
        runner_path = Path(config_arg).expanduser().resolve()
        runner = json.loads(runner_path.read_text())
        batch = Path(runner['batch']).resolve()
        manifest = json.loads((batch / 'manifest.json').read_text())
        if manifest.get('api_provider') != 'kimi':
            raise ValueError('Existing manifest must select api_provider=kimi')
        workers = runner.get('workers') or [{}]
        for worker in workers:
            provider = resolve_manifest_provider(
                manifest, {**runner, **worker}, require_credentials=not dry_run)
            check_provider(provider)
        preparation = None
    else:
        if socket.gethostname() != 'ZJU3DV-V02':
            raise ValueError('The built-in local preset requires host ZJU3DV-V02')
        if not 1024 <= base_port + gpu <= 65535:
            raise ValueError('Bridge port must be in 1024..65535')
        runtime_repo = Path(runtime_arg).expanduser().resolve()
        runtime = runtime_repo / 'operations/runtime_local'
        sim_python = runtime / '.venv/bin/python'
        env_source = runtime_repo / 'configs/inference/behavior_local_env.sh'
        transport_source = runtime_repo / 'scripts/local_worker_transport.py'
        if not sim_python.is_file() or not os.access(sim_python, os.X_OK):
            raise ValueError('Installed simulator Python unavailable: ' + str(sim_python))
        task_path = Path(task_arg).expanduser().resolve()
        task_bytes = task_path.read_bytes()
        if digest(task_bytes) != task_sha:
            raise ValueError('Pinned task manifest SHA256 mismatch; no batch created')
        catalog = json.loads(task_bytes)
        if len(catalog['tasks']) != 100:
            raise ValueError('The local preset requires the pinned 100-task catalog')
        tag = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
        batch = (Path(batch_arg).expanduser() if batch_arg else
                 Path(runs_arg).expanduser() / ('kimi_k31_pro_' + tag)).resolve()
        if batch.exists():
            raise ValueError('New batch directory already exists; use --config to continue it')
        if batch.is_relative_to(repo):
            raise ValueError('Keep generated batch files outside the source checkout')
        runner_path = batch / 'runner.json'
        spool = Path(spool_arg).expanduser().resolve() / ('kimi_' + tag)
        appdata = Path(cache_arg).expanduser().resolve() / ('kimi_' + tag) / ('gpu' + str(gpu))
        scratch = spool / ('simulator_tmp_gpu' + str(gpu))
        provider = resolve_provider(api_provider='kimi', model='kimi-k3.1-pro',
                                    reasoning_effort='low', require_credentials=not dry_run)
        check_provider(provider)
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
            row.update(run_id=f'mas_kimi_{tag}_{row["index"]:03d}_{row["task"]}_i301_s0_r1',
                       status='planned', stage='queued', attempt=1)
            tasks.append(row)
        validate_manifest_coverage(tasks, 100)
        provider_path = batch / 'kimi.toml'
        manifest = {
            'schema_version': 1, 'benchmark': 'BEHAVIOR Challenge 2026',
            'protocol': 'RGB four fixed cameras + ideal executor; one public instance per task',
            'official_submission_eligible': False, 'historical_results_imported': False,
            'standalone_batch': True, 'comparison_arm': 'kimi_api',
            'official_catalog_sha256': catalog['official_catalog_sha256'],
            'task_source': {'manifest': str(task_path), 'sha256': task_sha},
            'instruction_mode': catalog.get('instruction_mode', 'existing'),
            'instruction_counts': dict(Counter(t['instruction_source'] for t in tasks)),
            'api_provider': 'kimi', 'provider_config': str(provider_path),
            'controller_client': 'codex_cli', 'model': provider.model,
            'model_reasoning_effort': 'low', 'model_authentication': 'environment_api_key',
            'subscription_auth': False, 'agent_profile': 'skills',
            'goal_skill': 'hierarchical', 'require_task_notes': True,
            'observation_protocol': 'initialize_then_action_return_v1',
            'actuator_mode': 'original_ideal', 'demo_motion': False,
            'episode_budget_policy': 'unbounded', 'max_agent_steps': None,
            'model_timeout_seconds': None, 'simulator_runtime_max_seconds': None,
            # Required legacy CLI values are inactive under --unbounded-episode.
            'max_actions': 50, 'max_sim_steps': 20000,
            'legacy_budget_fields_scope': 'unmanaged_probe_compatibility_not_active_batch_limits',
            'startup_timeout_seconds': 1800, 'post_budget_finish_grace_seconds': 120,
            'source_path': str(repo), 'source_commit': source['commit'], 'source_tree': source['tree'],
            'source_sha256': source['source_sha256'],
            'source_freeze_status': 'working_tree_dirty' if source['dirty'] else 'clean_git_commit',
            'result_policy': 'official_task_evaluator_only_20261022', 'tasks': tasks,
        }
        uuids = {0: 'GPU-2b8f760b-8426-6048-d6a7-ea84765c5802',
                 1: 'GPU-eb6d2cfb-d887-6805-74e8-fa2e37a7e02f'}
        controller_path = os.pathsep.join(dict.fromkeys([
            str(Path.home() / '.local/bin'), str(Path(sys.executable).parent),
            *os.environ.get('PATH', '/usr/local/bin:/usr/bin:/bin').split(os.pathsep)]))
        runner = {
            'batch': str(batch), 'reports': str(batch / 'reports'),
            'source_path': str(repo), 'source_commit': source['commit'],
            'batch_tag': 'kimi-' + tag, 'supervisor_spool_dir': str(spool),
            'ssh': [sys.executable, str(batch / 'local_worker_transport.py'),
                    '--env', str(batch / 'simulator_env.sh'), 'local-v02'],
            'data_root': str(runtime), 'sim_python': str(sim_python),
            'sim_env': str(batch / 'simulator_env.sh'),
            'provider_config': str(provider_path), 'required_controller_env': ['KIMI_API_KEY'],
            'controller_path': controller_path, 'base_port': base_port,
            'workers': [{'id': 'local-gpu' + str(gpu), 'gpu': gpu, 'expected_gpu_uuid': uuids[gpu]}],
            'minimum_free_gpu_mib': 14336, 'simulator_gpu_memory_admission': False,
            'memory_budget_gib': 28, 'simulator_memory_max': '28G', 'startup_memory_gib': 12,
            'adaptive_memory_admission': True, 'memory_admission_profile': 'throughput',
            'adaptive_host_slot_count': 1, 'host_slot_memory_gib': 28,
            'host_worker_memory_budget_gib': {'local-v02': None},
            'shared_lease_dir': str(runtime_repo / 'operations/resource_leases_local'),
            'simulator_appdata_path': str(appdata), 'simulator_tmpdir': str(scratch),
            'simulator_env': {'MAS_VIDEO_RENDER_STRIDE': '1', 'MAS_VIDEO_RENDER_FLUSHES': '4',
                              'MAS_LOCAL_MANIPULATION': '1', 'MAS_RENDERER_PIXEL_OWNER': '1'},
            'isolate_client_storage': False, 'expected_task_count': 100, 'max_active_workers': 1,
            'resource_poll_seconds': 15, 'archive_workers': 1, 'max_pending_archives': 1,
            'startup_timeout_seconds': 1800, 'cleanup_grace_seconds': 120,
            'cleanup_retry_seconds': 15, 'worker_yield_seconds': 1,
            'publication_retry_seconds': 5, 'publication_flush_seconds': 10,
            'asset_preflight_timeout_seconds': 180, 'stop_on_infrastructure_failure': True,
            'export_spectator_video': True, 'native_fault_capture': False,
        }
        env_bytes = env_source.read_bytes()
        env_lines = env_bytes.decode().splitlines(keepends=True)
        if sum(line.startswith('mas_local_repo=') for line in env_lines) != 1:
            raise ValueError('Installed simulator environment has an unexpected layout')
        env_text = ''.join('mas_local_repo=' + shlex.quote(str(runtime_repo)) + '\n'
                           if line.startswith('mas_local_repo=') else line for line in env_lines)
        env_text += ('\nexport OMNIGIBSON_APPDATA_PATH=' + shlex.quote(str(appdata)) +
                     '\nexport TMPDIR=' + shlex.quote(str(scratch)) +
                     '\nexport OMNIGIBSON_GPU_ID="${GAP_BEHAVIOR_GPU_ID:-' + str(gpu) + '}"\n')
        transport_bytes = transport_source.read_bytes()
        if b'local-v02' not in transport_bytes or b'--env' not in transport_bytes:
            raise ValueError('Installed local transport does not support this host/environment')
        settings = {'provider': 'kimi', 'model': provider.model, 'reasoning_effort': 'low',
                    'base_url': provider.base_url, 'env_key': provider.env_key}
        outputs = {
            'runner.json': encode(runner), 'manifest.json': encode(manifest),
            'kimi.toml': ''.join(key + ' = ' + json.dumps(value) + '\n' for key, value in settings.items()),
            'simulator_env.sh': env_text, 'local_worker_transport.py': transport_bytes.decode(),
        }
        preparation = {
            'created_at': datetime.now(timezone.utc).isoformat(), 'source': source,
            'validation_level': 'configuration_only_no_simulator_started',
            'host': socket.gethostname(), 'controller_python': sys.executable,
            'task_source': manifest['task_source'], 'provider': provider.public_record(),
            'runtime_helpers': {str(env_source): digest(env_bytes),
                                str(transport_source): digest(transport_bytes)},
            'generated_sha256': {name: digest(text.encode()) for name, text in outputs.items()},
            'simulator_started': False, 'task_success': None,
        }

    executor = Path(runner.get('source_path', repo)).resolve()
    sources = [source] if executor == repo else [source, source_info(executor)]
    runner_args = ['--config', str(runner_path)] + (['--limit', limit_arg] if limit_arg else [])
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
        for folder in (spool, appdata, scratch):
            folder.mkdir(parents=True, exist_ok=True)
        with (batch / 'preparation.json').open('x') as stream:
            stream.write(encode(preparation))
        with (batch / 'journal.md').open('x') as stream:
            stream.write('# Kimi BEHAVIOR batch\n\n- Generated by run_behavior100_kimi.sh.\n'
                         '- New attempts; task identities and instructions preserved.\n'
                         '- Configuration prepared; task results are recorded separately.\n')
    print('Kimi batch: ' + str(batch), flush=True)
    print('Runner: ' + str(runner_path), flush=True)
    os.execv(sys.executable, [sys.executable, str(repo / 'scripts/run_behavior100.py'), *runner_args])


try:
    main()
except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.SubprocessError) as exc:
    sys.exit('Kimi launcher failed: ' + str(exc))
PY
