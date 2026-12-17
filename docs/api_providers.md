# BEHAVIOR API providers

The shared Codex/MCP controller supports three parallel API providers. It requires
Python 3.11+ and Codex CLI 0.165.0 or newer, with no vendor SDK or simulator imports.

| API provider | Exact model | Base URL | Credential environment |
| --- | --- | --- | --- |
| openai | gpt-6.1-sol | https://api.openai.com/v1 | OPENAI_API_KEY |
| kimi | kimi-k3.1-pro | https://api.moonshot.cn/v1 | KIMI_API_KEY |
| qwen | qwen4-max-preview | https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1 | QWEN_API_KEY |

All three defaults explicitly select `low` reasoning and native Responses.
Kimi uses the **Open Platform** key, distinct from a Coding Plan key.
Qwen requires a **Token Plan** key matching the Beijing endpoint; a general
pay-as-you-go DashScope key is insufficient. International accounts need an
explicit matching endpoint in the nonsecret configuration.

Qwen documents the preview from November 11, 2026 at 10:00 until November 25,
2026 at 24:00 (UTC+8), followed by retirement. The adapter preserves the exact
model ID and reports unavailability without fallback. The date is documentation,
not an additional episode cutoff.

Official references: [Kimi Responses/Codex](https://platform.kimi.com/docs/guide/codex-kimi.md),
[Qwen Codex setup](https://help.aliyun.com/zh/model-studio/codex),
[Qwen preview availability](https://help.aliyun.com/zh/model-studio/qwen4-max-preview).

## Configuration and compatibility

The sibling modules `manipulation_agent.providers.openai`, `.kimi`, and `.qwen`
declare immutable `ProviderSpec` values. The common resolver returns a
`ResolvedProvider`; the Codex adapter consumes its protocol settings.
Run-local model catalogs declare image input, context and reasoning capabilities.
Summary requests are disabled for Kimi/Qwen, with provider-returned events still
preserved. These providers use local compaction. MCP RGB stays in the native handler.

Hosted Qwen connections are direct. The Qwen Codex client clears inherited
`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and their lowercase forms, and sets both
`NO_PROXY` and `no_proxy` to `*` in its own environment. Same-session recovery
retains this environment, and the Qwen diagnostic relay also bypasses proxies.
The launching shell and other providers keep their existing proxy settings.

MCP advertises nullable arguments with equivalent `anyOf` branches. On the Qwen
Responses endpoint, JSON Schema `type` arrays produce quoted integers, numbers
and target objects. The interface conversion preserves the execution contracts;
the harness still rejects strings, booleans and out-of-range arguments. Preflight
accepts both equivalent spellings so prepared episodes remain compatible.

The three tracked examples are `configs/providers/openai.toml`, `kimi.toml`,
and `qwen.toml`. Only these nonsecret fields are accepted:

- `provider`, `model`, `reasoning_effort`, `base_url`, `env_key`;
- `request_max_retries`, `stream_max_retries`, `stream_idle_timeout_ms`.

Explicit model/effort arguments override TOML, which overrides the preset.
These initial API presets support the three exact model IDs above; another
model needs an explicit capability definition. Effort levels: OpenAI
`low/medium/high/xhigh/max`; Kimi `low/high/max`; Qwen `low/medium/xhigh`.

`--provider-config` requires `--api-provider`; both are exclusive with the legacy
`--model-provider-profile`. Omitting the new flags preserves existing Codex provider
and login behavior, GPT defaults and historical model selection. `--client kimi`
continues to mean the Kimi CLI. Local Qwen inference in other branches is also
distinct from `--client codex --api-provider qwen`.

Keep keys in the selected environment variables. The resolver rejects URL
credentials/query strings and unknown TOML fields. It does not copy or edit login
files, change HOME/CODEX_HOME, or record key values. A temporary Bash session can
read a key without echo or command-history storage:

```bash
read -r -s -p 'Kimi Open Platform key: ' KIMI_API_KEY
export KIMI_API_KEY
```

Set OPENAI_API_KEY and QWEN_API_KEY similarly in the process launching the
controller/supervisor. Manage persistent service credentials outside the repository.

## Bounded API smoke diagnostic

Use the project Python environment, from the checkout:

```bash
PYTHONPATH=src python -m manipulation_agent.providers.probe \
  --api-provider kimi --output /tmp/mas-api-smoke-kimi

PYTHONPATH=src python -m manipulation_agent.providers.probe \
  --api-provider qwen --provider-config configs/providers/qwen.toml \
  --output /tmp/mas-api-smoke-qwen

PYTHONPATH=src python -m manipulation_agent.providers.probe \
  --api-provider openai --output /tmp/mas-api-smoke-openai
```

Each output directory must be new and outside tracked run data. Defaults are
120 seconds, 12 HTTP requests and 10 MCP fixture calls. `--timeout` and
`--max-requests` change diagnostic limits; these do not limit BEHAVIOR episodes.
If an account returns HTTP 429 during this short multi-turn diagnostic, use
`--request-interval-seconds 21 --timeout 180` to space request starts. The interval
is recorded in `probe.json`; `probe_http.jsonl` records nonsecret HTTP statuses.
Choose an interval that fits the account's actual rate limits. This setting only
paces the diagnostic, not BEHAVIOR task execution.

The actual Codex adapter uses `vision_policy.system_prompt("minimal")` and a
synthetic stdio MCP server. It checks initial four-view colors, an intentional
failed wait with fresh RGB, a second wait with the current revision, final colors,
a returned random feedback token, and a successful finish receipt. A bounded
loopback relay checks outbound model/effort and exact PNG hashes without logging
Authorization or full request bodies.

`probe.json` records source, host, interpreter, PID, client version, resolved
provider, limits and checks. Raw/canonical Codex events, fixture calls and
nonsecret request metadata remain available. Local fake APIs are labeled
`codex_rgb_protocol_fixture`; official API smoke uses `api_rgb_tool_smoke`.
Neither is BEHAVIOR evidence or a task-success result. Missing keys return
`not_validated` and exit 3 before API/MCP execution; failures exit 2; passes exit 0.

## Episode and batch entrypoints

Against an already prepared bridge:

```bash
PYTHONPATH=src python scripts/run_model_controller.py \
  --client codex --api-provider kimi \
  --provider-config configs/providers/kimi.toml \
  --instruction 'The public task instruction' \
  --mcp-command python \
  --mcp-args-json '["-m","manipulation_agent.mcp_server","--bridge","http://127.0.0.1:29430"]' \
  --output /tmp/mas-kimi-controller
```

New API controllers default to no wall timeout; explicit `--timeout` remains
available for diagnostics. Legacy controllers retain their default 900 seconds.
The existing initialize/act/look/finish, skills/task_notes, MCP serialization,
finish cleanup and same-session recovery paths are shared.

The supervisor records the source commit, content hash and dirty state; local
edits are allowed. An explicit `source_commit` must match the executor checkout.
Prepare a batch using the pinned catalog, BDDL
and capability files:

```bash
PYTHONPATH=src python scripts/prepare_behavior100.py \
  --official /external/pinned-official-catalog.json \
  --bddl /external/pinned-bddl --capabilities /external/pinned-capabilities.json \
  --api-provider qwen --provider-config configs/providers/qwen.toml \
  --output /external/new-batch/manifest.json

PYTHONPATH=src python scripts/run_behavior100.py --config /external/new-batch/config.json
```

New manifests record `api_provider`, exact `model`, `model_reasoning_effort`,
`controller_client=codex_cli`, and `episode_budget_policy=unbounded`. No action,
physics-step or episode wall cutoff is imposed. Startup and cleanup watchdogs
remain separate. API batch preflight rejects other controllers and requires an
explicit `unbounded` or `configured_limits` policy.

### Shared launcher: edit the shell configuration, then run

The local preset writes simulator episodes to `simulator_run_root` separately
from the installed, read-only `data_root`. Simulator output, supervisor spool,
temporary files and private Codex sessions/state are stored on NAS. The
`BEHAVIOR_SIMULATOR_RUN_ROOT` and `BEHAVIOR_SPOOL_ROOT` variables override the
two output roots. Existing local output paths remain compatibility symlinks.
Quota preflight checks the configured write mounts when a run root is explicit;
it does not apply an input-only `/home` quota to NAS evidence output.

On the prepared `ZJU3DV-V02` host, `scripts/run_behavior100_kimi.sh` generates a
new batch for **Kimi, Qwen or GPT**. Its historical filename remains the entrypoint
for all three providers. All editable defaults live in the opening `CONFIG=(...)`
block; `launch_behavior100_api.py` validates, freezes and launches the configuration.
No runner JSON, provider TOML or budget JSON needs to be maintained by hand.

Edit these entries inside the existing `CONFIG` block, keeping the other entries:

```bash
[api_provider]="gpt"          # kimi | qwen | gpt (openai is also accepted)
[model]=""                    # empty selects that provider's preset
[reasoning_effort]="low"
[runner_config]=""            # empty creates a new batch; a path resumes frozen settings
[gpu]="0,1"                  # shared queue, one worker per card; 0 or 1 selects one card
[runner.max_active_workers]="2"
[runner.adaptive_host_slot_count]="2"
[task_limit]="all"            # positive integer or all
[max_agent_steps]="50"        # empty means unlimited
[max_sim_steps]="20000"       # empty means unlimited
[episode_timeout_seconds]="1800"  # empty means unlimited
```

Then start from any working directory:

```bash
bash /home/liqi/agentic_mobile_manipulation/scripts/run_behavior100_kimi.sh
```

| `api_provider` | Preset model | Credential variable |
| --- | --- | --- |
| `kimi` | `kimi-k3.1-pro` | `KIMI_API_KEY` |
| `qwen` | `qwen4-max-preview` | `QWEN_API_KEY` |
| `gpt` / `openai` | `gpt-6.1-sol` | `OPENAI_API_KEY` |

The same top block contains each provider's model/endpoint/key-name preset,
optional selected-model and endpoint overrides, API retry settings, the external
credential-file path, runtime paths, pinned catalog hash, GPU UUIDs, memory
admission, startup/cleanup watchdogs and publication settings. Qwen selects the
hosted API, not local inference. Exact model and reasoning capabilities are checked
against the shared provider definitions; unsupported selections fail explicitly.

Put the selected key in the external `env_file` (default
`~/.config/agentic_mobile_manipulation/api-keys.env`) or export its variable before
launching. Keep real credentials out of the shell file and Git. The current
editable settings resume the local Qwen4-Max-Preview / low batch with its existing
50-attempt budget. New-batch GPU defaults select both cards, with two execution
slots and two host slots. Leave all episode limits empty for unbounded execution.

For a new batch, `[gpu]="0,1"` (or `--gpu 0,1`) creates workers for GPU 0 and GPU 1
inside one supervisor. Available workers take different pending tasks from the
same queue; a worker can take the next task as soon as its previous episode is
cleaned up and archive backpressure permits. Tasks are not divided into fixed
per-card lists. Each worker has its pinned GPU UUID, independent simulator appdata
and temporary directories, and bridge port `base_port + gpu` (61440 and 61441 with
the current port setting). Shared GPU leases and host memory admission still apply.
Use `[gpu]="0"` / `[gpu]="1"`, or `--gpu 0` / `--gpu 1`, to select one card.
`task_limit` and `--limit` count pending tasks across the whole shared queue.

Live terminal status is enabled by default with `[console_progress]="true"`.
The original shell command prints resource waits, initialization stages, model
calls, action feedback and independent results, with waiting heartbeats about
every 30 seconds. Set this entry to `false` to disable the display. Detailed
evidence files are preserved in either mode, and the switch applies to both new
batches and resumed batches.

Limits are independently optional; exhausting any configured limit stops further
actions. Leave all three budget entries empty for the existing unbounded mode.
Set `[dry_run]="true"` in `CONFIG`, or append `--dry-run`, to inspect settings without
creating files, loading credentials, calling an API or starting a simulator.

`max_agent_steps` counts each new `act`/`look` attempt, including failed requests.
Request-ID replays, initialization, skill reads, task notes and finish are free.
`max_sim_steps` counts the existing `sim_steps` / `env.step` control-step counter;
volume-sampler internal physics ticks are separate. The adapter checks this limit
before each environment step. `episode_timeout_seconds` may be fractional and
begins after simulator readiness and the MCP handshake, immediately before the
model starts. No legacy action, tool-call or per-action step cap is added. Action
or simulation-step exhaustion returns the final RGB and allows a separate
120-second finish grace; wall-time expiry can close immediately. Independent
evaluation still runs, and its task-success result is recorded separately from
budget exhaustion and controller closure.

The effective limits are frozen in the new manifest as `episode_limits` under
`episode_budget_policy=configured_limits`. An empty `batch_dir` creates a unique
output directory; a manually supplied directory must be new and outside the
checkout. To continue a batch, set the top `runner_config` entry to its printed
`runner.json` path. The batch's frozen provider, model, GPU workers and budgets then take
precedence over new-batch entries in the shell; `task_limit` still selects how many
pending tasks to run. Existing records and settings are preserved.

The current local batch uses `runner_nas_actlook50_all_dual_gpu.json`, a separate
revision of `runner_nas_actlook50_all.json` in the same batch directory. It adds
GPU 1, sets both execution and adaptive host slot limits to two, and supplies
separate per-worker appdata and temporary paths. The batch, checkpoint, completed
attempts, provider, model and budget stay the same. The original runner remains
available; the revision and its validation are recorded in the batch journal and
`configuration_revisions`. An existing supervisor reads its configuration at
startup, so the updated script selects this revision on its next launch.

Previous command-line flags remain optional overrides (`--help` lists them).
Explicit new-batch CLI overrides cannot accompany `--config`. The legacy
`--budget-config` JSON input still accepts `max_agent_steps`, `max_sim_steps`,
and `timeout_seconds`; nonempty shell/CLI budget entries take precedence over
that file. `--limit` counts tasks, not actions, and is mutually exclusive with `--all`.

Worker configuration accepts a global/per-worker `provider_config` path,
`model_provider_gateway`, and `isolate_client_storage`. Model and effort stay
batch-wide. Before simulator allocation the supervisor checks Codex and credentials
and resolves settings. Each attempt saves the effective provider and configuration
hash, plus nonsecret frozen TOML beside its controller directory. Both normal and
adopted-startup launches use this snapshot. Configuration drift on restart is
rejected before launching another policy; running/archived policies retain their
original configuration.

Authentication, permission, invalid-request, model-unavailable and explicit quota
exhaustion are terminal. Retryable 429/5xx/stream failures retain the same thread
and live episode. Whole tasks are not automatically restarted. Official independent
evaluation remains the task-success criterion; finish, exit and evidence quality
remain separate checks.

## Regression checks

```bash
PYTHONPATH=src python -m pytest -q tests/test_api_providers.py \
  tests/test_clients.py tests/test_provider_recovery.py tests/test_provider_gateway.py \
  tests/test_behavior100.py tests/test_unbounded_episode.py tests/test_episode_deadline.py
```

The protocol tests use the installed Codex CLI, local fake Responses SSE and real
stdio fixtures with dummy credentials. They verify exact models, `low`, four PNG
inputs, failure feedback, finish, authentication rejection and incomplete streams.
Real API acceptance requires a separate smoke result with valid account keys.
