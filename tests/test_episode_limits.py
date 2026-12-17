"""CPU budget contracts only; these fixtures are not simulator task evidence."""
import json
import importlib.util
from pathlib import Path
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from manipulation_agent import bridge, vision_cli
from manipulation_agent.contracts import Budget, SkillError
from manipulation_agent.deadline import EpisodeDeadline, validate_execution_clock, write_execution_clock
from manipulation_agent.episode_limits import validate_episode_limits
from manipulation_agent.observations.mock_rgb import MockRGBBackend
from manipulation_agent.omnigibson_backend import OmniGibsonBackend
from manipulation_agent.providers import ProviderError
from manipulation_agent.providers.batch import resolve_manifest_provider
from manipulation_agent.records import Recorder, read_run
from manipulation_agent.vision_harness import VisionHarness
import test_batch_lifecycle as lifecycle


def episode(tmp_path, limits):
    limits = validate_episode_limits(limits)
    recorder = Recorder(tmp_path / 'episode', {'backend': 'mock'})
    backend = MockRGBBackend(recorder.output)
    backend.deadline = EpisodeDeadline()
    h = VisionHarness(backend, recorder, Budget(max_actions=1, max_calls=1, max_sim_steps=1,
                                              wall_seconds=limits['timeout_seconds']),
                      profile='minimal', episode_limits=limits)
    h.start_standalone_clock()
    return h


def act(h, rid='act'):
    return h.call('act', {'primitive': 'toggle_on', 'revision': h.revision,
                         'target': {'image_ref': h.snapshot['images'][0]['image_ref'],
                                    'point': [.5, .5]}}, rid)


@pytest.mark.parametrize('value', [{}, [], {'unknown': 1}, {'max_agent_steps': True},
                                 {'max_agent_steps': 1.5}, {'max_sim_steps': 0},
                                 {'max_sim_steps': -1}, {'timeout_seconds': False},
                                 {'timeout_seconds': float('nan')}, {'timeout_seconds': float('inf')}])
def test_invalid_limits_are_rejected(value):
    with pytest.raises(ValueError):
        validate_episode_limits(value)


@pytest.mark.parametrize('limits', [{'max_agent_steps': 2}, {'max_sim_steps': 3},
                                  {'timeout_seconds': .5},
                                  {'max_agent_steps': 2, 'max_sim_steps': 3, 'timeout_seconds': 60}])
def test_configured_clock_is_frozen_and_keeps_independent_optional_limits(tmp_path, limits):
    limits = validate_episode_limits(limits)
    path = tmp_path / 'clock.json'
    clock = write_execution_clock(path, limits['timeout_seconds'], episode_limits=limits)
    assert write_execution_clock(path, limits['timeout_seconds'], episode_limits=limits) == clock
    assert clock['budget_policy'] == 'configured_limits'
    deadline = EpisodeDeadline(clock_path=path)
    if limits['timeout_seconds'] is None:
        assert deadline.unix is None and deadline.remaining() is None
    else:
        assert clock['episode_deadline_unix'] - clock['execution_started_at_unix'] == limits['timeout_seconds']
    with pytest.raises(ValueError):
        write_execution_clock(path, 100, episode_limits={'timeout_seconds': 100})
    with pytest.raises(ValueError):
        validate_execution_clock({**clock, 'execution_budget_seconds': 1234})


def test_action_limit_counts_failures_but_not_replays_or_initialize(tmp_path):
    h = episode(tmp_path, {'max_agent_steps': 2})
    for i in range(5):
        assert h.call('initialize', {}, 'init' + str(i))['ok']
    failed = h.call('act', {}, 'invalid')
    assert not failed['ok'] and h.agent_steps == 1
    assert h.call('act', {}, 'invalid') == failed
    assert act(h)['ok']
    assert act(h, 'blocked')['error']['code'] == 'agent_step_budget_exhausted'
    assert h.agent_steps == 2
    assert h.call('finish', {'outcome': 'achieved', 'reason': 'fixture'}, 'finish')['closed']
    assert read_run(h.recorder.output)['task_success'] is True


def test_sim_limit_caps_executor_and_retains_final_rgb_and_evaluation(tmp_path):
    h = episode(tmp_path, {'max_sim_steps': 2})
    h.backend.execute_visual = Mock(wraps=h.backend.execute_visual)
    assert act(h, 'one')['ok']
    reply = act(h, 'two')
    assert reply['ok'] and reply['observation']['capture']['sim_step'] == 2
    assert h.backend.execute_visual.call_args.args[2] == 1
    assert reply['execution_budget']['sim_steps_remaining'] == 0
    assert act(h, 'three')['error']['code'] == 'sim_step_budget_exhausted'
    assert h.backend.execute_visual.call_count == 2
    assert h.agent_steps == 2
    assert h.call('finish', {'outcome': 'achieved', 'reason': 'fixture'}, 'finish')['closed']
    run = read_run(h.recorder.output)
    assert run['task_success'] is True and run['sim_step_budget_exhausted'] is True


def test_native_adapter_checks_every_env_step_even_if_executor_ignores_remaining_limit():
    backend = OmniGibsonBackend.__new__(OmniGibsonBackend)
    backend.steps = 3
    backend.episode_step_limit = 3
    backend.env = Mock()
    with pytest.raises(SkillError, match='Simulation step budget exhausted'):
        backend._step(None)
    backend.env.step.assert_not_called()


def test_physics_cap_interrupts_active_action_with_structured_error_and_fresh_rgb(tmp_path):
    h = episode(tmp_path, {'max_sim_steps': 2})
    h.backend.env = Mock()
    h.backend.env.step.return_value = (None, None, None, None, None)
    h.backend.evaluator = SimpleNamespace(metrics=[])
    def overlong_action(*args, **kwargs):
        for _ in range(10):
            OmniGibsonBackend._step(h.backend, None)
    h.backend.execute_visual = overlong_action
    reply = act(h)
    assert reply['error']['code'] == 'sim_step_budget_exhausted'
    assert reply['error']['world_may_have_changed'] is True
    assert h.backend.env.step.call_count == h.backend.steps == 2
    assert reply['observation']['capture']['sim_step'] == 2


def test_combined_limits_stop_at_first_exhausted_budget(tmp_path):
    h = episode(tmp_path, {'max_agent_steps': 10, 'max_sim_steps': 1, 'timeout_seconds': 60})
    assert act(h)['ok']
    assert act(h, 'blocked')['error']['code'] == 'sim_step_budget_exhausted'
    assert h.deadline.remaining() > 0
    assert h.agent_steps == 1


def test_wall_clock_starts_after_preparation_and_allows_evaluation_after_expiry(tmp_path):
    h = episode(tmp_path, {'timeout_seconds': 5})
    clock = h.deadline.clock
    assert h.recorder.run['execution_started_at_unix'] == clock['execution_started_at_unix']
    with patch('manipulation_agent.deadline.time.time', return_value=clock['episode_deadline_unix'] + 1):
        assert act(h)['error']['code'] == 'episode_timeout'
        assert h.backend.steps == 0
        assert h.call('finish', {'outcome': 'aborted', 'reason': 'fixture'}, 'finish')['closed']
    assert read_run(h.recorder.output)['termination_reason'] == 'episode_deadline_exceeded'


def test_budget_closure_grace_still_scores_without_controller_finish(tmp_path):
    h = episode(tmp_path, {'max_sim_steps': 1})
    act(h)
    h.episode_budget_exhausted_at = time.monotonic() - 121
    with patch.object(bridge, 'CLOSED_REPLAY_SECONDS', 0):
        bridge.serve(h, 0)
    assert h.closed and read_run(h.recorder.output)['task_success'] is True


def test_clock_mismatch_is_rejected_before_actions(tmp_path):
    h = episode(tmp_path, {'max_sim_steps': 2})
    clock = write_execution_clock(tmp_path / 'other.json', None, episode_limits={'max_sim_steps': 3})
    h.deadline = EpisodeDeadline(clock_path=tmp_path / 'other.json')
    h._clock_recorded = False
    with pytest.raises(ValueError, match='limits differ'):
        act(h)
    assert h.backend.steps == 0 and clock['episode_deadline_unix'] is None


def test_api_batch_accepts_explicit_limits_and_rejects_hidden_timeout():
    manifest = {'api_provider': 'kimi', 'model': 'kimi-k3.1-pro',
                'episode_budget_policy': 'configured_limits',
                'episode_limits': {'max_agent_steps': 5}, 'model_timeout_seconds': None}
    assert resolve_manifest_provider(manifest, {}, require_credentials=False).id == 'kimi'
    with pytest.raises(ProviderError):
        resolve_manifest_provider({**manifest, 'model_timeout_seconds': 90}, {}, require_credentials=False)


@pytest.mark.parametrize('limits', [{'max_agent_steps': 5}, {'max_sim_steps': 10},
                                  {'timeout_seconds': .5}])
def test_supervisor_arms_exact_limits_and_adopts_no_wall_policy(tmp_path, limits):
    limits = validate_episode_limits(limits)
    runner = lifecycle.LifecycleTests().runner(tmp_path)
    runner.source = Path(__file__).resolve().parents[1]
    runner._config.update(id='fixture', ssh=['ssh', 'fixture'], sim_python=sys.executable, gpu=0)
    runner.manifest = {'episode_budget_policy': 'configured_limits', 'episode_limits': limits}
    command = shlex.split(runner.execution_clock_command(tmp_path / 'clock.json', 1800)[-1])
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=10)
    clock = json.loads(result.stdout)
    assert clock['execution_budget_seconds'] == limits['timeout_seconds']
    controller = tmp_path / 'controller'
    controller.mkdir()
    (controller / 'controller.json').write_text(json.dumps({'execution_clock': clock, **clock}))
    row = runner.rows[0]
    runner.controller_metadata(row, controller)
    assert row['execution_started_at_unix'] == clock['execution_started_at_unix']
    assert row['episode_deadline_unix'] == clock['episode_deadline_unix']
    assert row['budget_basis'] == 'configured_limits'


def test_remote_launcher_passes_frozen_limits_to_simulator_cli(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('limited_remote',
        Path(__file__).resolve().parents[1] / 'scripts/behavior100_remote.py')
    remote = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(remote)
    limits = validate_episode_limits({'max_sim_steps': 100, 'timeout_seconds': 60})
    row = {'index': 0, 'run_id': 'fixture_r1', 'task': 'fixture', 'instance': 301,
           'seed': 0, 'instruction': 'Synthetic task.'}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'tasks': [row], 'episode_budget_policy': 'configured_limits',
        'episode_limits': limits, 'agent_profile': 'minimal', 'model': 'kimi-k3.1-pro',
        'max_actions': 50, 'max_sim_steps': 20000}))
    (tmp_path / 'preflight').mkdir()
    monkeypatch.setenv('MAS_UNIT', 'fixture')
    monkeypatch.setenv('MAS_GPU_UUID', 'fixture')
    monkeypatch.setattr(sys, 'argv', ['remote', 'simulate', '--manifest', str(manifest),
        '--index', '0', '--gpu', '0', '--port', '12345', '--unit', 'fixture', '--data-root', str(tmp_path)])
    with patch.object(remote, 'preflight', return_value={'status': 'passed', 'gpu_uuid': 'fixture'}), \
            patch.object(remote, 'assets', return_value={'status': 'passed'}), \
            patch.object(remote.os, 'execv') as execute:
        remote.main()
    argv = execute.call_args.args[1]
    assert json.loads(argv[argv.index('--episode-limits-json') + 1]) == limits
    assert '--unbounded-episode' not in argv and '--max-agent-steps' not in argv


def test_vision_cli_uses_configured_limits_without_legacy_caps(tmp_path, monkeypatch):
    def policy(h, port):
        h.start_standalone_clock()
        assert h.sim_step_limit == 1 and h.agent_step_limit == 5
        assert h.budget.wall_seconds == .5
        act(h)
        h.call('finish', {'outcome': 'achieved', 'reason': 'fixture'}, 'finish')
    monkeypatch.setattr(bridge, 'serve', policy)
    monkeypatch.setattr(sys, 'argv', ['vision_cli', '--backend', 'mock', '--output', str(tmp_path / 'run'),
                                    '--agent-profile', 'minimal', '--episode-limits-json',
                                    json.dumps({'max_agent_steps': 5, 'max_sim_steps': 1, 'timeout_seconds': .5})])
    assert vision_cli.main() == 0
