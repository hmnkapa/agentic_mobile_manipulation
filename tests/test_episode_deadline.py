"""CPU regressions for closure integrity and execution clocks excluding startup."""
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from manipulation_agent.deadline import DEADLINE_STEP_SENTINEL, EpisodeDeadline, write_execution_clock
from manipulation_agent import bridge
from manipulation_agent.observations.mock_rgb import MockRGBBackend
from manipulation_agent.records import Recorder
from manipulation_agent.vision_harness import VisionHarness
from manipulation_agent.clients.types import ClientCapability


class EpisodeDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.output=Path(self.folder.name)/'episode'
        self.recorder=Recorder(self.output,{'backend':'mock','observation_mode':'rgb_only'})
        self.backend=MockRGBBackend(self.output)
        self.backend.deadline=EpisodeDeadline(200)
        self.clock=100.0
        self.clock_patch=patch('manipulation_agent.deadline.time.time',side_effect=lambda:self.clock)
        self.clock_patch.start();self.addCleanup(self.clock_patch.stop)
        self.h=VisionHarness(self.backend,self.recorder,profile='minimal')

    def act(self,request_id='act'):
        return self.h.call('act',{'primitive':'toggle_on','revision':self.h.revision,
                                 'target':{'image_ref':self.h.snapshot['images'][0]['image_ref'],
                                           'point':[.5,.5]}},request_id)

    def test_public_remaining_time_is_after_execution_without_rearming_or_scene_state(self):
        initialized = self.h.call('initialize', {}, 'first')
        self.assertEqual(initialized['execution_budget']['remaining_seconds'], 100)
        original = self.backend.execute_visual
        def slow_action(*args, **kwargs):
            result = original(*args, **kwargs)
            self.clock += 35
            return result
        self.backend.execute_visual = slow_action
        reply = self.act()
        self.assertEqual(reply['execution_budget'], {
            'remaining_seconds': 65.0,
            'scope': 'execution_wall_time_excluding_initialization',
        })
        self.assertEqual(self.h.deadline.unix, 200)
        self.clock = 150
        # Historical retry evidence remains idempotent, including its timestamped budget.
        self.assertEqual(self.h.call('initialize', {}, 'first'), initialized)
        self.clock = 201
        expired = self.act('late')
        self.assertEqual(expired['execution_budget']['remaining_seconds'], 0)
        self.assertEqual(expired['error']['code'], 'episode_timeout')
        self.assertTrue(self.h.call('finish', {'outcome':'blocked','reason':'time'}, 'finish')['closed'])

    def test_video_failure_does_not_prevent_or_replace_score_and_finish_event(self):
        self.act()
        self.backend.finalize_video=Mock(side_effect=RuntimeError('incomplete frames'))
        self.backend.evaluate=Mock(wraps=self.backend.evaluate)
        args={'outcome':'achieved','reason':'fixture'}
        reply=self.h.call('finish',args,'finish')
        self.assertTrue(reply['closed'])
        self.backend.finalize_video.assert_not_called()
        persisted=json.loads((self.output/'run.json').read_text())
        self.assertTrue(persisted['task_success'])
        self.assertEqual(persisted['scoring']['status'],'passed')
        events=[json.loads(line) for line in (self.output/'events.jsonl').read_text().splitlines()]
        self.assertEqual(events[-1]['kind'],'tool_result')
        self.h.finalize_recording()
        persisted=json.loads((self.output/'run.json').read_text())
        self.assertTrue(persisted['task_success'])
        self.assertEqual(persisted['video']['status'],'failed')
        self.assertEqual(persisted['status'],'passed')
        self.clock=201
        self.assertEqual(self.h.call('finish',args,'finish'),reply)
        self.backend.evaluate.assert_called_once()
        self.assertEqual(self.act('after-close')['error']['code'],'episode_closed')

    def test_expired_queued_action_never_reaches_executor(self):
        self.backend.execute_visual=Mock(wraps=self.backend.execute_visual)
        self.clock=200
        reply=self.act()
        self.assertEqual(reply['error']['code'],'episode_timeout')
        self.backend.execute_visual.assert_not_called()
        self.assertEqual(self.h.actions,0)
        # Closure can still independently score, but a score cannot erase timeout.
        self.backend.on=True
        reply=self.h.call('finish',{'outcome':'aborted','reason':'deadline'},'deadline')
        self.assertTrue(reply['closed'])
        self.assertTrue(self.recorder.run['task_success'])
        self.assertEqual(self.recorder.run['episode_outcome'],'timeout')
        self.assertEqual(self.recorder.run['termination_reason'],'episode_deadline_exceeded')
        self.assertEqual(self.recorder.run['status'],'failed')

    def test_managed_execution_continues_past_all_legacy_episode_counters(self):
        self.h.actions=self.h.budget.max_actions
        self.h.calls=self.h.budget.max_calls
        self.backend.steps=self.h.budget.max_sim_steps
        before_steps=self.backend.steps
        self.backend.execute_visual=Mock(wraps=self.backend.execute_visual)
        reply=self.act('after-legacy-limits')
        self.assertTrue(reply['ok'])
        self.assertEqual(self.h.actions,81)
        self.assertEqual(self.h.calls,241)
        self.assertEqual(self.backend.steps,20001)
        self.assertEqual(self.backend.execute_visual.call_args.args[2],DEADLINE_STEP_SENTINEL-before_steps)
        self.assertFalse(self.recorder.run['execution_limit_policy']['legacy_limits_active'])
        # The real deadline still wins, including after those counters overflow.
        self.clock=200
        self.assertEqual(self.act('after-real-deadline')['error']['code'],'episode_timeout')
        self.backend.execute_visual.assert_called_once()

    def test_unmanaged_and_locally_armed_episodes_retain_explicit_counter_limits(self):
        for arm_local in (False,True):
            with self.subTest(arm_local=arm_local):
                self.backend.deadline=EpisodeDeadline()
                self.backend.steps=0
                self.h=VisionHarness(self.backend,self.recorder,profile='minimal')
                if arm_local:self.h.start_standalone_clock()
                self.h.actions=self.h.budget.max_actions
                self.assertEqual(self.act('action-limit')['error']['code'],'budget_exhausted')
                self.h.actions=0
                self.backend.steps=self.h.budget.max_sim_steps
                self.assertEqual(self.act('step-limit')['error']['code'],'budget_exhausted')
                self.backend.steps=0
                self.h.calls=self.h.budget.max_calls
                self.assertEqual(self.h.call('initialize',{},'call-limit')['error']['code'],'budget_exhausted')
                self.assertTrue(self.h.call('finish',{'outcome':'aborted','reason':'fixture'},'finish-limit')['closed'])

    def test_expiry_inside_action_stops_refresh_and_invalidates_old_revision(self):
        def execute(*args,**kwargs):
            self.backend.steps+=1
            self.clock=201
            self.backend.deadline.check(changed=True)
        self.backend.execute_visual=execute
        before_capture=self.backend.capture
        reply=self.act()
        self.assertEqual(reply['error']['code'],'episode_timeout')
        self.assertTrue(reply['error']['world_may_have_changed'])
        self.assertEqual(self.backend.capture,before_capture)
        self.assertEqual(self.h.revision,1)

    def test_evaluator_failure_is_missing_score_not_false_or_fabricated_q(self):
        self.backend.evaluate=Mock(side_effect=ValueError('invalid evaluator state'))
        reply=self.h.call('finish',{'outcome':'blocked','reason':'fixture'},'finish')
        self.assertTrue(reply['closed'])
        run=json.loads((self.output/'run.json').read_text())
        self.assertIsNone(run['task_success'])
        self.assertEqual(run['evaluation'],{})
        self.assertEqual(run['scoring']['status'],'failed')
        self.assertNotIn('Q',run)

    def test_finish_before_deadline_latches_execution_even_if_scoring_runs_late(self):
        def evaluate():
            self.clock=201
            return {'task_success':True,'protocol':'fixture'}
        self.backend.evaluate=evaluate
        self.h.call('finish',{'outcome':'achieved','reason':'fixture'},'finish')
        self.assertEqual(self.recorder.run['status'],'passed')
        self.assertEqual(self.recorder.run['execution_finished_at_unix'],100)
        self.assertFalse(self.recorder.run['deadline_expired_at_finish'])
        self.assertTrue(self.recorder.run['evaluation_finished_after_deadline'])
        self.assertNotIn('timeout',self.recorder.run)

    def test_bridge_automatically_closes_at_deadline_without_a_model_finish(self):
        self.clock=201
        with patch.object(bridge,'CLOSED_REPLAY_SECONDS',0):
            bridge.serve(self.h,0)
        self.assertTrue(self.h.closed)
        self.assertEqual(self.recorder.run['episode_outcome'],'timeout')
        events=[json.loads(line) for line in (self.output/'events.jsonl').read_text().splitlines()]
        self.assertTrue(any(e['kind']=='tool_result' and e['request_id']=='episode-deadline-finish' for e in events))

    def test_pending_external_clock_ignores_startup_age_and_rebases_observation_jobs(self):
        path=Path(self.folder.name)/'execution_clock.json'
        self.h.deadline=self.backend.deadline=EpisodeDeadline(clock_path=path)
        self.h.started=time.monotonic()-4000
        self.clock=4100
        reply=self.h.call('initialize',{},'before-model')
        self.assertTrue(reply['ok'])
        self.assertFalse(self.h.deadline.expired)
        self.assertIsNone(self.h.deadline.unix)
        self.assertNotIn('execution_budget', reply)
        clock=write_execution_clock(path,1800)
        reply=self.h.call('initialize',{},'model-first-observe')
        self.assertTrue(reply['ok'])
        self.assertEqual(reply['execution_budget']['remaining_seconds'],1800)
        self.assertEqual(self.recorder.run['execution_started_at_unix'],4100)
        self.assertEqual(self.recorder.run['episode_deadline_unix'],5900)
        self.assertLess(time.monotonic()-self.h.started,1)
        job=self.h.surround.start()['job']['job_id']
        self.h.surround.tick();self.h.surround.tick()
        self.assertEqual(self.h.surround.get(job)['job']['status'],'passed')


class ExecutionClockFileTests(unittest.TestCase):
    def test_clock_is_atomic_idempotent_and_loaded_only_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'execution_clock.json';reader=EpisodeDeadline(clock_path=path)
            with patch('manipulation_agent.deadline.time.time',return_value=100):
                self.assertTrue(reader.managed)
                self.assertIsNone(reader.unix)
                self.assertFalse(reader.expired)
            with patch('manipulation_agent.deadline.time.time',return_value=4000):
                self.assertFalse(reader.expired)  # Arbitrarily long startup has no task deadline.
                first=write_execution_clock(path,1800)
                raw=path.read_bytes();mtime=path.stat().st_mtime_ns
                self.assertEqual(reader.unix,5800)
            with patch('manipulation_agent.deadline.time.time',return_value=4100):
                second=write_execution_clock(path,3600)
                self.assertEqual(first,second)
                self.assertEqual(path.read_bytes(),raw)
                self.assertEqual(path.stat().st_mtime_ns,mtime)
            path.unlink()  # Proves a loaded reader does not poll or reset its clock.
            with patch('manipulation_agent.deadline.time.time',return_value=5800):
                self.assertTrue(reader.expired)


class ControllerDeadlineTests(unittest.TestCase):
    def setUp(self):
        capability = ClientCapability('codex', 'available', 'fixture', '/fixture/codex')
        probe = patch('manipulation_agent.clients.codex.CodexAdapter.probe', return_value=capability)
        probe.start()
        self.addCleanup(probe.stop)

    @staticmethod
    def write_finish(output):
        (output / 'model_events.jsonl').write_text(json.dumps({
            'type': 'item.completed', 'item': {
                'type': 'mcp_tool_call', 'server': 'manipulation', 'tool': 'finish',
                'result': {'content': [{'type': 'text', 'text': '{"ok":true,"closed":true}'}]}}}) + '\n')

    def controller(self, name):
        spec=importlib.util.spec_from_file_location(name,
            Path(__file__).resolve().parents[1]/'scripts'/'run_codex_controller.py')
        controller=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(controller)
        return controller

    def test_handshake_consumes_remaining_task_time_before_model_wait(self):
        from manipulation_agent.clients.types import ClientRunResult
        controller=self.controller('deadline_controller')
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'controller';clock=[100.0];observed={}
            def preflight(*args,**kwargs):
                observed['preflight_timeout']=kwargs['timeout']
                clock[0]=130.0
                return {'status':'passed'}
            def run(adapter, project, output, timeout, on_start):
                observed['model_timeout']=timeout
                on_start(123456)
                self.write_finish(output)
                clock[0]=149.0
                return ClientRunResult(0,False,149.0,19.0,123456,finish_received=True)
            decode=json.loads
            def decode_after_policy(text,*args,**kwargs):
                if text.startswith('{"type": "item.completed"'):clock[0]=151.0
                return decode(text,*args,**kwargs)
            argv=['--model','fixture','--instruction','fixture','--mcp-command','fixture',
                  '--mcp-args-json','[]','--output',str(output),'--timeout','1800','--deadline-unix','150']
            with patch('manipulation_agent.deadline.time.time',side_effect=lambda:clock[0]), \
                 patch.object(controller,'check_server',side_effect=preflight), \
                 patch('manipulation_agent.clients.codex.CodexAdapter.run',new=run), \
                 patch.object(controller,'source_version',return_value={'fixture':True}), \
                 patch.object(controller.json,'loads',side_effect=decode_after_policy), \
                 patch.object(controller,'export_summaries',return_value={}):
                self.assertEqual(controller.main(argv),0)
            self.assertEqual(observed,{'preflight_timeout':50.0,'model_timeout':20.0})
            record=json.loads((output/'controller.json').read_text())
            self.assertEqual(record['episode_deadline_unix'],150)
            self.assertEqual(record['effective_timeout_seconds'],20)
            self.assertEqual(record['policy_finished_at_unix'],149)
            self.assertNotIn('timeout',record)

    def test_timeout_with_partial_raw_json_still_persists_controller_terminal_record(self):
        from manipulation_agent.clients.types import ClientRunResult
        controller=self.controller('timeout_controller')
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'controller';clock=[100.0]
            def run(adapter, project, output, timeout, on_start):
                self.assertEqual(timeout,50)
                on_start(123456)
                (output/'model_events.jsonl').write_text('{"type":"unfinished')
                clock[0]=151.0
                return ClientRunResult(-15,True,151.0,51.0,123456)
            argv=['--model','fixture','--instruction','fixture','--mcp-command','fixture',
                  '--mcp-args-json','[]','--output',str(output),'--timeout','1800','--deadline-unix','150']
            with patch('manipulation_agent.deadline.time.time',side_effect=lambda:clock[0]), \
                 patch.object(controller,'check_server',return_value={'status':'passed'}), \
                 patch('manipulation_agent.clients.codex.CodexAdapter.run',new=run), \
                 patch.object(controller,'source_version',return_value={'fixture':True}), \
                 patch.object(controller,'export_summaries',return_value={}):
                self.assertEqual(controller.main(argv),-15)
            record=json.loads((output/'controller.json').read_text())
            self.assertEqual(record['termination_reason'],'episode_deadline_exceeded')
            self.assertTrue(record['timeout'])
            self.assertEqual(record['event_decode_errors']['line_numbers'],[1])
            self.assertEqual((output/'model_events.jsonl').read_text(),'{"type":"unfinished')

    def test_private_clock_arms_after_handshake_and_before_model_with_full_execution_budget(self):
        from manipulation_agent.clients.types import ClientRunResult
        controller=self.controller('execution_clock_controller')
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'controller';clock_path=Path(folder)/'execution_clock.json'
            current=[100.0];order=[];waits={}
            def preflight(*args,**kwargs):
                self.assertFalse(clock_path.exists());order.append('handshake')
                waits['handshake']=kwargs['timeout'];current[0]=130.0
                return {'status':'passed'}
            def arm(command,**kwargs):
                self.assertEqual(command,['fixture-clock']);self.assertEqual(order,['handshake'])
                order.append('clock')
                return type('Completed',(),{'stdout':json.dumps(write_execution_clock(clock_path,1800))})()
            def run(adapter, project, output, timeout, on_start):
                self.assertTrue(clock_path.exists())
                order.append('model');waits['model']=timeout
                on_start(123456);self.write_finish(output)
                return ClientRunResult(0,False,130.0,0.0,123456,finish_received=True)
            argv=['--model','fixture','--instruction','fixture','--mcp-command','fixture',
                  '--mcp-args-json','[]','--output',str(output),'--timeout','1800',
                  '--execution-clock-command-json','["fixture-clock"]']
            with patch('manipulation_agent.deadline.time.time',side_effect=lambda:current[0]), \
                 patch.object(controller,'check_server',side_effect=preflight), \
                 patch.object(controller.subprocess,'run',side_effect=arm), \
                 patch('manipulation_agent.clients.codex.CodexAdapter.run',new=run), \
                 patch.object(controller,'source_version',return_value={'fixture':True}), \
                 patch.object(controller,'export_summaries',return_value={}):
                self.assertEqual(controller.main(argv),0)
            self.assertEqual(order,['handshake','clock','model'])
            self.assertEqual(waits,{'handshake':90,'model':1800})
            record=json.loads((output/'controller.json').read_text())
            self.assertEqual(record['execution_started_at_unix'],130)
            self.assertEqual(record['episode_deadline_unix'],1930)
            self.assertTrue(record['startup_excluded_from_execution_budget'])


if __name__=='__main__':unittest.main()
