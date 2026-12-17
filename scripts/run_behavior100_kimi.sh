#!/usr/bin/env bash
# Historical filename; shared BEHAVIOR100 API launcher for Kimi, Qwen and GPT.
set +x
set -euo pipefail

# ==================== CONFIG: edit this section for normal runs ====================
# Edit the settings below, then run bash /home/liqi/agentic_mobile_manipulation/scripts/run_behavior100_kimi.sh
# Keep credentials in the external env_file or exported environment variables; never store real keys here.
behavior_user="${USER:-$(id -un)}"
runtime_repo="${BEHAVIOR_RUNTIME_REPO:-$HOME/agentic_mobile_manipulation}"
behavior_nas_root="/mnt/nas/home--${behavior_user}/agentic_mobile_manipulation"
declare -A CONFIG=(
    # Provider: kimi | qwen | gpt (openai is also accepted). Empty model/base_url/env_key use that provider's preset.
    [api_provider]="qwen"
    [model]="qwen4-max-preview"
    [reasoning_effort]="low"
    [base_url]=""
    [env_key]=""
    [env_file]="${XDG_CONFIG_HOME:-$HOME/.config}/agentic_mobile_manipulation/api-keys.env"
    [request_max_retries]=""
    [stream_max_retries]=""
    [stream_idle_timeout_ms]=""

    # Defaults for the three API providers. Qwen selects the hosted API, not local inference.
    [preset.kimi.model]="kimi-k3.1-pro"
    [preset.kimi.base_url]="https://api.moonshot.cn/v1"
    [preset.kimi.env_key]="KIMI_API_KEY"
    [preset.qwen.model]="qwen4-max-preview"
    [preset.qwen.base_url]="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
    [preset.qwen.env_key]="QWEN_API_KEY"
    [preset.openai.model]="gpt-6.1-sol"
    [preset.openai.base_url]="https://api.openai.com/v1"
    [preset.openai.env_key]="OPENAI_API_KEY"

    # Task count means episodes: a positive integer or all. Empty episode limits are unbounded; combine as needed.
    [task_limit]="all"
    [gpu]="0,1"  # One worker per GPU, sharing a single task queue; 0 or 1 selects one card.
    [base_port]="61440"
    [max_agent_steps]="50"
    [max_sim_steps]=""
    [episode_timeout_seconds]=""
    [agent_profile]="skills"
    [goal_skill]="hierarchical"
    [require_task_notes]="true"

    # Empty runner_config creates a batch; an existing runner.json resumes its frozen model/GPU/budget.
    # Empty batch_dir generates a unique directory; an explicit path must be new and outside the source checkout.
    [runner_config]="/mnt/nas/home--liqi/agentic_mobile_manipulation/behavior_api_runs/qwen4-max-preview_20261115_021356_867866/runner_nas_actlook50_all_dual_gpu.json"
    [batch_dir]=""
    [reports_dir]=""
    [console_progress]="true"  # Print live stages, model calls, results and waiting heartbeats.
    [dry_run]="false"
    [budget_config]=""  # Legacy JSON budget input; edit the three limits above for normal use.

    # Installed local runtime and task inputs. Changing runtime_repo updates the derived paths below.
    [runtime_repo]="$runtime_repo"
    [controller_python]="${BEHAVIOR_PYTHON:-$runtime_repo/.venv/bin/python}"
    [data_root]="$runtime_repo/operations/runtime_local"
    [simulator_run_root]="${BEHAVIOR_SIMULATOR_RUN_ROOT:-$behavior_nas_root/behavior_runtime_outputs/runtime_local/runs}"
    [sim_python]="$runtime_repo/operations/runtime_local/.venv/bin/python"
    [sim_env_source]="$runtime_repo/configs/inference/behavior_local_env.sh"
    [transport_source]="$runtime_repo/scripts/local_worker_transport.py"
    [task_manifest]="${BEHAVIOR_TASK_MANIFEST:-$runtime_repo/operations/qwen_local_runtime/manifest.json}"
    [task_manifest_sha256]="${BEHAVIOR_TASK_MANIFEST_SHA256:-47280fd3b14631e4d2ec2874fb2e6c195b6111aafa033a64207c421025c91598}"
    [run_root]="${BEHAVIOR_RUN_ROOT:-$behavior_nas_root/behavior_api_runs}"
    [spool_root]="${BEHAVIOR_SPOOL_ROOT:-$behavior_nas_root/behavior_runtime_outputs/api_spool}"
    [cache_root]="${BEHAVIOR_CACHE_ROOT:-$behavior_nas_root/simulator_cache}"
    [shared_lease_dir]="$runtime_repo/operations/resource_leases_local"
    [controller_path_prefix]="$HOME/.local/bin"
    [required_host]="ZJU3DV-V02"
    [worker_host]="local-v02"
    [gpu_uuid_0]="GPU-2b8f760b-8426-6048-d6a7-ea84765c5802"
    [gpu_uuid_1]="GPU-eb6d2cfb-d887-6805-74e8-fa2e37a7e02f"
    [timezone]="Asia/Shanghai"

    # Resource, initialization, cleanup and archive settings are separate from episode execution limits.
    # runner.* accepts JSON numbers/true/false or plain strings. A null host memory budget adds no extra cap.
    # Disable GPU memory admission as well as its threshold; zero alone would require a nearly idle GPU.
    [runner.minimum_free_gpu_mib]="0"
    [runner.simulator_gpu_memory_admission]="false"
    [runner.memory_budget_gib]="28"
    [runner.simulator_memory_max]="28G"
    [runner.startup_memory_gib]="12"
    [runner.adaptive_memory_admission]="true"
    [runner.memory_admission_profile]="throughput"
    [runner.adaptive_host_slot_count]="2"
    [runner.host_slot_memory_gib]="28"
    [host_worker_memory_budget_gib]="null"
    [runner.isolate_client_storage]="true"
    [runner.max_active_workers]="2"
    [runner.resource_poll_seconds]="15"
    [runner.archive_workers]="1"
    [runner.max_pending_archives]="1"
    [runner.startup_timeout_seconds]="1800"
    [runner.cleanup_grace_seconds]="120"
    [runner.cleanup_retry_seconds]="15"
    [runner.worker_yield_seconds]="1"
    [runner.publication_retry_seconds]="5"
    [runner.publication_flush_seconds]="10"
    [runner.asset_preflight_timeout_seconds]="180"
    [runner.stop_on_infrastructure_failure]="true"
    [runner.export_spectator_video]="true"
    [runner.native_fault_capture]="false"
    [simulator_env.MAS_VIDEO_RENDER_STRIDE]="1"
    [simulator_env.MAS_VIDEO_RENDER_FLUSHES]="4"
    [simulator_env.MAS_LOCAL_MANIPULATION]="1"
    [simulator_env.MAS_RENDERER_PIXEL_OWNER]="1"

    # Required legacy CLI fields do not limit managed episodes; only the three episode limits above apply.
    [legacy_max_actions]="50"
    [legacy_max_sim_steps]="20000"
)
# ==================== CONFIG END: shared launch logic below ====================

usage() {
    cat <<'HELP'
Usage:
  Edit CONFIG at the beginning of this file, then run:
    bash /home/liqi/agentic_mobile_manipulation/scripts/run_behavior100_kimi.sh
  Optional read-only preview:
    bash /home/liqi/agentic_mobile_manipulation/scripts/run_behavior100_kimi.sh --dry-run

Shared launcher: kimi / qwen / gpt (alias for openai), native Responses through
one controller per episode. Current defaults are set in the top CONFIG block.
All model, budget, path and resource settings are in the top CONFIG block.
Keys stay in the external env_file or exported credential variables.
A nonempty runner_config resumes a batch's frozen model, GPU workers and budget.
New batches default to GPU 0 and 1 sharing one queue, with one episode per card.
Live terminal status is enabled by CONFIG[console_progress]; set it to false to disable.

Optional command-line overrides (not needed for normal use):
  --provider NAME / --api-provider NAME   kimi | qwen | gpt | openai
  --model NAME                 Exact supported model ID
  --reasoning-effort LEVEL     Provider-supported reasoning effort
  --base-url URL / --env-key NAME
  --config FILE                Resume frozen batch; rejects new-batch CLI overrides
  --batch-dir DIR / --base-port N
  --gpu IDS                   0,1 for both cards; 0 or 1 for one card
  --python FILE / --env-file FILE
  --limit N / --all            Pending task count (mutually exclusive)
  --max-agent-steps N          act/look attempts, including failed requests
  --max-sim-steps N            env.step calls, excluding sampler physics ticks
  --episode-timeout-seconds N  Execution duration, excluding initialization
  --budget-config FILE         Legacy JSON budget input; budget flags take precedence
  --dry-run                   No files, credentials, API calls or simulator starts
  -h, --help                  Show help only

Empty budget settings impose no cutoff. Exhausting any configured limit stops
further actions; action/step limits allow a separate finish grace. --config
preserves existing settings. New output directories are never overwritten.
HELP
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 2
}

keys_explicit=false
new_batch_options=false
task_selection=""
while (($#)); do
    case "$1" in
        --config|--batch-dir|--gpu|--base-port|--python|--env-file|--limit|--budget-config|--max-agent-steps|--max-sim-steps|--episode-timeout-seconds|--provider|--api-provider|--model|--reasoning-effort|--base-url|--env-key)
            (($# >= 2)) || fail "$1 requires a value"
            [[ -n "$2" && "$2" != --* ]] || fail "$1 requires a value"
            case "$1" in
                --config) CONFIG[runner_config]="$2" ;;
                --python) CONFIG[controller_python]="$2" ;;
                --env-file) CONFIG[env_file]="$2"; keys_explicit=true ;;
                --limit)
                    [[ "$task_selection" != all ]] || fail "--limit and --all are mutually exclusive"
                    [[ "$2" =~ ^[1-9][0-9]*$ ]] || fail "--limit must be a positive integer"
                    CONFIG[task_limit]="$2"; task_selection=limit ;;
                *)
                    case "$1" in
                        --provider|--api-provider) key=api_provider ;;
                        --episode-timeout-seconds) key=episode_timeout_seconds ;;
                        *) key="${1#--}"; key="${key//-/_}" ;;
                    esac
                    CONFIG[$key]="$2"; new_batch_options=true ;;
            esac
            shift 2 ;;
        --all)
            [[ "$task_selection" != limit ]] || fail "--limit and --all are mutually exclusive"
            CONFIG[task_limit]=all; task_selection=all; shift ;;
        --dry-run) CONFIG[dry_run]=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option (see --help)" ;;
    esac
done

if [[ -n "${CONFIG[runner_config]}" ]] && "$new_batch_options"; then
    fail "--config cannot be combined with new-batch options"
fi
[[ "${CONFIG[dry_run]}" == true || "${CONFIG[dry_run]}" == false ]] || fail "dry_run must be true or false"
command -v "${CONFIG[controller_python]}" >/dev/null 2>&1 || fail "Python unavailable; edit controller_python or supply --python"
behavior_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$behavior_repo/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

if [[ "${CONFIG[dry_run]}" == false ]]; then
    keys_file="${CONFIG[env_file]}"
    if [[ -n "$keys_file" && -f "$keys_file" && -r "$keys_file" ]]; then
        set -a
        source "$keys_file"
        set +a
    elif "$keys_explicit"; then
        fail "Cannot read the requested credential environment file"
    fi
fi

settings=()
for key in "${!CONFIG[@]}"; do
    settings+=(--setting "$key" "${CONFIG[$key]}")
done
exec "${CONFIG[controller_python]}" -B "$behavior_repo/scripts/launch_behavior100_api.py" "${settings[@]}"
