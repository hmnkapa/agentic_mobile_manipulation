"""Run a bounded real Codex/API RGB diagnostic, never a BEHAVIOR submission."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from ipaddress import ip_address
from urllib.parse import urlsplit
from pathlib import Path
import secrets
import sys

from . import SPECS, ProviderError, resolve_provider, classify_error, require_codex_version
from .probe_mcp import png, view_colors
from .probe_transport import relay
from ..clients import ClientConfig, get_adapter
from ..clients.events import write_derived_events
from ..mcp_preflight import check_server
from ..records import now, source_version, write_json
from ..tools import tool_specs
from ..vision_policy import system_prompt

INSTRUCTION = (
    'This is a CPU image/API diagnostic, not a real robot task. Call initialize and remember the color '
    'shown in each of the four views (front/back/left/right). Colors are red, green, blue, yellow. '
    'Then call act primitive=wait, target=null, placement_yaw_degrees=null, wait_seconds=0.1, '
    'using the current revision. The first wait intentionally fails with diagnostic_retry and fresh RGB. '
    'Inspect the feedback and call wait once more with the new revision. Read the final four colors '
    'and feedback_token. Finish outcome=achieved with reason containing ONLY a JSON object: '
    '{"initial":{"front":"COLOR","back":"COLOR","left":"COLOR","right":"COLOR"},'
    '"final":{"front":"COLOR","back":"COLOR","left":"COLOR","right":"COLOR"},"feedback_token":"TOKEN"}. '
    'Use actual pixels and the returned token. Receive closed=true.'
)


def run_probe(api_provider, output, *, provider_config=None, model=None, reasoning_effort=None,
              timeout=120, max_requests=12, seed=None, request_interval_seconds=0):
    if timeout <= 0 or max_requests <= 0:
        raise ValueError('Diagnostic timeout and request budget must be positive')
    if not math.isfinite(request_interval_seconds) or request_interval_seconds < 0:
        raise ValueError('Request interval must be finite and nonnegative')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    record = {'status': 'running', 'validation_level': 'api_rgb_tool_smoke',
              'evidence_kind': 'real_api_with_mock_mcp', 'benchmark_run': False,
              'task_success': None, 'api_provider': api_provider, 'started_at': now(),
              'host': os.uname().nodename, 'interpreter': sys.executable, 'source': source_version(),
              'timeout_seconds': timeout, 'max_requests': max_requests,
              'request_interval_seconds': request_interval_seconds}
    try:
        provider = resolve_provider(api_provider=api_provider, provider_config=provider_config,
                                    model=model, reasoning_effort=reasoning_effort, require_credentials=False)
        record['model_provider'] = provider.public_record()
        try:
            local_fixture = ip_address(urlsplit(provider.base_url).hostname).is_loopback
        except ValueError:
            local_fixture = False
        if local_fixture:
            record.update(validation_level='codex_rgb_protocol_fixture', evidence_kind='local_api_with_mock_mcp')
        provider.check_credentials()
    except ProviderError as exc:
        record.update(status='not_validated', error={'code': exc.code, 'message': str(exc)}, finished_at=now())
        write_json(output / 'probe.json', record)
        return record
    adapter = get_adapter('codex')
    capability = adapter.probe()
    if capability.status == 'available':
        try:
            require_codex_version(capability.version)
        except ProviderError as exc:
            capability = replace(capability, status='unsupported', reason=str(exc))
    record['client_capability'] = asdict(capability)
    if capability.status != 'available':
        record.update(status='not_validated', error={'code': 'codex_unavailable'}, finished_at=now())
        write_json(output / 'probe.json', record)
        return record
    seed = secrets.randbits(48) if seed is None else seed
    expected = {str(revision): view_colors(seed, revision) for revision in range(3)}
    write_json(output / 'probe_expected.json', {'colors': expected, 'source': 'synthetic_png_fixture'})
    controller = output / 'controller'
    controller.mkdir()
    # Codex filters inherited PYTHONPATH. Pin the fixture to this installed or
    # source package, rather than accidentally importing another editable checkout.
    bootstrap = ('import sys; sys.path.insert(0, ' + repr(str(Path(__file__).resolve().parents[2]))
                 + '); from manipulation_agent.providers.probe_mcp import main; main()')
    mcp_args = ['-c', bootstrap, '--output', str(output), '--seed', str(seed)]
    try:
        with relay(provider.base_url, output, max_requests=max_requests, timeout=min(30, timeout),
                   request_interval_seconds=request_interval_seconds, direct=provider.id == 'qwen') as (url, state):
            bounded_provider = replace(provider, gateway=url, request_max_retries=0, stream_max_retries=0)
            config = ClientConfig('codex', provider.model, INSTRUCTION, sys.executable, mcp_args, controller,
                                  timeout=timeout, agent_profile='minimal', reasoning_effort=provider.reasoning_effort,
                                  api_provider=provider.id, resolved_provider=bounded_provider)
            project = adapter.prepare_project(config, system_prompt('minimal'),
                                               [t['name'] for t in tool_specs('minimal')])
            # Diagnostic state belongs to this invocation, not the user's policy sessions.
            project.argv[2:2] = ['--ephemeral']
            project.argv += ['-c', 'log_dir=' + json.dumps(str(controller / 'native_logs')),
                             '-c', 'sqlite_home=' + json.dumps(str(controller / 'native_state'))]
            record['mcp_preflight'] = check_server(sys.executable, mcp_args, tool_specs('minimal'), controller,
                                                   timeout=min(15, timeout))
            def on_start(pid):
                record['pid'] = pid
                write_json(output / 'probe.json', record)
            process = adapter.run(project, controller, timeout, on_start)
            parsed = adapter.parse(controller / 'model_events.jsonl')
            write_derived_events(controller, parsed, 'codex')
            record.update(process=asdict(process), formal_finish_observed=parsed.formal_finish_observed,
                          tools_called=parsed.tools_called, requests=state['requests'],
                          provider_failure=classify_error(parsed.raw_events))
        path = output / 'probe_mcp_result.json'
        result = json.loads(path.read_text()) if path.exists() else {}
        path = output / 'probe_requests.jsonl'
        requests = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        hashes = {value for r in requests for value in r['image_sha256']}
        wanted = {hashlib.sha256(png(color)).hexdigest() for color in view_colors(seed, 0).values()}
        wire_ok = bool(requests) and all(r['model'] == provider.model and
                   (r['reasoning'] or {}).get('effort') == provider.reasoning_effort for r in requests)
        record.update(image_hashes_verified=wanted <= hashes, reasoning_effort_verified=wire_ok,
                      color_and_feedback_verified=bool(result.get('passed')))
        passed = (parsed.formal_finish_observed and result.get('passed') and wire_ok
                  and wanted <= hashes and not process.timed_out)
        record['status'] = 'passed' if passed else 'failed'
    except (OSError, ValueError, RuntimeError) as exc:
        record.update(status='failed', error={'code': 'probe_failed', 'type': type(exc).__name__})
    record['finished_at'] = now()
    write_json(output / 'probe.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api-provider', choices=list(SPECS), required=True)
    parser.add_argument('--provider-config', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--reasoning-effort')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--max-requests', type=int, default=12)
    parser.add_argument('--request-interval-seconds', type=float, default=0,
                        help='Minimum interval between diagnostic API request starts; useful for low RPM accounts')
    args = parser.parse_args()
    if args.timeout <= 0 or args.max_requests <= 0:
        parser.error('Diagnostic timeout and request budget must be positive')
    if not math.isfinite(args.request_interval_seconds) or args.request_interval_seconds < 0:
        parser.error('Request interval must be finite and nonnegative')
    result = run_probe(args.api_provider, args.output, provider_config=args.provider_config,
                       model=args.model, reasoning_effort=args.reasoning_effort,
                       timeout=args.timeout, max_requests=args.max_requests,
                       request_interval_seconds=args.request_interval_seconds)
    print(json.dumps({'status': result['status'], 'api_provider': args.api_provider,
                      'record': str(args.output.resolve() / 'probe.json'),
                      'validation_level': result['validation_level']}))
    return 0 if result['status'] == 'passed' else 3 if result['status'] == 'not_validated' else 2


if __name__ == '__main__':
    raise SystemExit(main())
