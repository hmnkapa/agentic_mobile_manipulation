"""Codex command preparation, preserving the existing evaluated CLI configuration."""
import json
import os
from pathlib import Path
import shutil
from uuid import UUID

from .base import ClientAdapter
from .types import PreparedProject
from ..deadline import tool_wait_seconds
from ..providers import resolve_provider


class CodexAdapter(ClientAdapter):
    name = "codex"

    def prepare_resume(self, project, thread_id, prompt):
        """Resume one recorded Codex thread against the same MCP episode."""
        UUID(thread_id)
        prefix = project.mcp_prefix
        original = project.argv[len(prefix)+1:] if prefix else project.argv
        if original[:2] != ['codex', 'exec']:
            raise ValueError('This Codex resume path requires an exec project')
        command = ['codex', 'exec', 'resume']
        workspace = project.cwd
        args = original[2:]
        index = 0
        while index < len(args):
            flag = args[index]
            if flag == '--cd':
                workspace = Path(args[index + 1])
                index += 2
            elif flag == '--sandbox':
                command += ['-c', 'sandbox_mode=' + json.dumps(args[index + 1])]
                index += 2
            elif flag == '-':
                index += 1
            else:
                command.append(flag)
                index += 1
        command += [thread_id, '-']
        if prefix:
            command = [*prefix, '--', *command]
        return PreparedProject(command, workspace, prompt, env_overlay=project.env_overlay,
                               native_sessions=project.native_sessions, client_storage=project.client_storage,
                               mcp_prefix=prefix, provider=project.provider)

    def prepare_project(self, config, instructions, tool_names):
        provider = config.resolved_provider or resolve_provider(
            api_provider=config.api_provider, provider_config=config.provider_config,
            model=config.model, reasoning_effort=config.reasoning_effort,
            legacy_profile=config.model_provider_profile, gateway=config.model_provider_gateway)
        workspace = config.output / "empty_workspace"
        workspace.mkdir()
        command = ["codex", "exec", "--ignore-user-config", "--skip-git-repo-check", "--json",
                   "--sandbox", "read-only", "--model", config.model, "--cd", str(workspace.resolve()),
                   "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
                   "-c", "project_doc_max_bytes=0", "-c", 'model_reasoning_summary="auto"',
                   "-c", "mcp_optional_startup_grace_ms=0",
                   # Keep RGB delivery in Codex's native MCP handler, even when
                   # the model catalog selects code_mode_only. Model-authored
                   # JS can drop images before forwarding the tool result.
                   "-c", 'features.code_mode.direct_only_tool_namespaces=["mcp__manipulation"]',
                   "-c", "developer_instructions=" + json.dumps(instructions)]
        effort = config.reasoning_effort if config.reasoning_effort is not None else (provider.reasoning_effort if provider else None)
        if effort is not None:
            command += ['-c', 'model_reasoning_effort=' + json.dumps(effort)]
        if provider:
            for key, value in provider.codex_overrides(config.output).items():
                command += ['-c', key + '=' + json.dumps(value)]
        native_sessions = None
        storage = None
        prefix = []
        if config.isolate_client_storage:
            wrapper = shutil.which("bwrap")
            if not wrapper:
                raise RuntimeError("Client storage isolation requires bubblewrap")
            native_sessions = (config.output / "native_sessions").resolve()
            native_sessions.mkdir()
            client_root = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
            # bubblewrap cannot bind onto a symlink destination. Mount its real
            # directory so Codex still follows the existing sessions symlink,
            # while writes remain isolated in this episode's private directory.
            session_mount = (client_root / "sessions").resolve()
            if not session_mount.is_dir():
                raise RuntimeError("Expected existing native sessions directory")
            local_root = os.environ.get("MAS_CLIENT_STATE_ROOT")
            if not local_root:
                raise RuntimeError("MAS_CLIENT_STATE_ROOT must name project-local writable storage")
            state = Path(local_root).resolve() / config.output.name
            state.mkdir(parents=True, exist_ok=False)
            command += ["-c", "sqlite_home=" + json.dumps(str(state)),
                        "-c", "log_dir=" + json.dumps(str((config.output / "native_logs").resolve()))]
            prefix = [wrapper, "--die-with-parent", "--bind", "/", "/", "--dev-bind", "/dev", "/dev",
                      "--proc", "/proc", "--bind", str(native_sessions), str(session_mount)]
            command = [*prefix, "--", *command]
            storage = {"sessions": str(native_sessions), "sqlite": str(state),
                       "auth_copied": False, "home_changed": False}
        for feature in ("shell_tool", "unified_exec", "plugins", "apps", "hooks", "view_image", "multi_agent",
                        "browser_use", "computer_use", "image_generation"):
            command += ["--disable", feature]
        server = {"command": config.mcp_command, "args": config.mcp_args, "enabled_tools": tool_names,
                  "startup_timeout_sec": 60, "required": True,
                  "tool_timeout_sec": tool_wait_seconds(config.timeout), "default_tools_approval_mode": "approve"}
        for key, value in server.items():
            command += ["-c", f"mcp_servers.manipulation.{key}=" + json.dumps(value)]
        command += ["-"]
        env_overlay = {}
        if provider and provider.id == 'qwen':
            # Hosted Qwen must connect directly even when the launching shell
            # exports a proxy. Keep the policy local to this model process;
            # prepare_resume carries the same overlay into every continuation.
            env_overlay = {key: '' for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY',
                                               'http_proxy', 'https_proxy', 'all_proxy')}
            env_overlay.update(NO_PROXY='*', no_proxy='*')
        return PreparedProject(command, None, config.prompt, env_overlay=env_overlay, native_sessions=native_sessions,
                               client_storage=storage, mcp_prefix=prefix,
                               provider=provider.public_record() if provider else None)
