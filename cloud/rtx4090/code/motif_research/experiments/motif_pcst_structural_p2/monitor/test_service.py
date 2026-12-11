"""Controller regressions, separate from the frozen numerical experiment tests."""
import json
import time
import unittest
from unittest.mock import patch
from urllib.request import Request,urlopen
from urllib.error import HTTPError

import service


class ControllerTests(unittest.TestCase):
    def test_live_worker_matches_actual_pid_and_working_directory(self):
        status=service.read(service.RESULTS/'status.json')
        if status.get('state') not in ('running','loading','baseline'):
            self.skipTest('No active experiment to inspect')
        self.assertTrue(service.live_worker(status))
        self.assertFalse(service.live_worker(dict(pid=2147483646)))

    def test_interrupted_worker_schedules_checkpoint_resume(self):
        status=dict(state='failed',error='',traceback='logits = backbone.score(...): KeyboardInterrupt')
        runner=service.Runner(True)
        runner.initialized=True
        runner.active=True
        with patch.object(service,'read',return_value=status),patch.object(service,'live_worker',return_value=False),\
             patch.object(service,'finished',return_value=False),patch.object(service,'latest_log',return_value=None),\
             patch.object(service,'tail',return_value='KeyboardInterrupt'),patch.object(runner,'record'),patch.object(runner,'start_child') as start:
            runner.tick()
        self.assertTrue(runner.enabled)
        self.assertEqual(runner.attempts,1)
        self.assertGreater(runner.next_attempt,time.time())
        start.assert_not_called()

    def test_validation_failure_does_not_auto_retry(self):
        status=dict(state='failed',error='counterfactual batch context changed full-graph logits')
        runner=service.Runner(True)
        runner.initialized=True
        runner.active=True
        with patch.object(service,'read',return_value=status),patch.object(service,'live_worker',return_value=False),\
             patch.object(service,'finished',return_value=False),patch.object(service,'latest_log',return_value=None),\
             patch.object(service,'tail',return_value='ValueError'),patch.object(runner,'record'),patch.object(runner,'start_child') as start:
            runner.tick()
        self.assertFalse(runner.enabled)
        self.assertTrue(runner.last_failure)
        start.assert_not_called()

    def test_http_progress_uses_persisted_query_counts(self):
        with urlopen('http://127.0.0.1:8769/api/status',timeout=10) as r:
            data=json.load(r)
        profile=service.read(service.ROOT/'configs/pilot.json')
        self.assertEqual(data['total'],200 if profile.get('enabled') else 2146)
        self.assertEqual(data['completed'],sum(g['completed'] for g in data['graphs']))
        self.assertTrue(data['smoke_passed'])
        self.assertEqual(data['smoke_count'],80)
        self.assertEqual(data['config']['llm_api_requests'],0)
        self.assertIn(data['state'],('running','attention','starting','complete'))
        if not data['controller']['active']:
            self.assertNotEqual(data['state'],'running')

    def test_replay_cache_mismatch_is_a_validation_failure(self):
        self.assertTrue(service.validation_failure('P1 replay cache mismatch: FBIngram_25:618:0:R4'))
        self.assertFalse(service.validation_failure('KeyboardInterrupt'))

    def test_pilot_resume_never_selects_full(self):
        runner=service.Runner(False)
        status=service.read(service.RESULTS/'status.json')
        if not service.read(service.ROOT/'configs/pilot.json').get('enabled'):
            self.skipTest('Pilot profile not selected')
        command=runner.command(dict(status,mode='pilot',error=''))
        self.assertIn('--pilot',command)
        self.assertNotIn('--full',command)

    def test_download_rejects_workspace_escape(self):
        with self.assertRaises(HTTPError) as result:
            urlopen('http://127.0.0.1:8769/download?file=../../../../Windows/win.ini',timeout=5)
        self.assertEqual(result.exception.code,404)

    def test_controller_rejects_cross_origin_actions(self):
        request=Request('http://127.0.0.1:8769/api/resume',data=b'{}',method='POST',headers={'Origin':'https://example.org'})
        with self.assertRaises(HTTPError) as result:
            urlopen(request,timeout=5)
        self.assertEqual(result.exception.code,403)


if __name__=='__main__': unittest.main(verbosity=2)
