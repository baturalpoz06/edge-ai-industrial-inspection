"""Stage supervision failures stop before later experiment stages."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
from baseline.workflow import workflow


class WorkflowTests(unittest.TestCase):
    def test_stage_failure_is_reaped_and_stops(self):
        with tempfile.TemporaryDirectory() as d:
            store=Path(d);(store/'file-manifest.json').write_text('[]')
            process=Mock();process.wait.return_value=1;process.returncode=1;process.poll.return_value=1
            with patch('baseline.workflow.subprocess.Popen',return_value=process) as popen:
                with self.assertRaises(RuntimeError):workflow(store,store,1)
            self.assertEqual(popen.call_count,1)
            records=json.loads((store/'stage-timings.json').read_text())
            self.assertTrue(records[0]['supervisor_child_reaped'])
            self.assertEqual(records[0]['exit_code'],1)

    def test_timeout_interrupts_and_reaps_child(self):
        with tempfile.TemporaryDirectory() as d:
            store=Path(d);(store/'file-manifest.json').write_text('[]')
            process=Mock();process.pid=99999;process.wait.side_effect=[subprocess.TimeoutExpired('probe',1),130];process.returncode=130;process.poll.return_value=130
            with patch('baseline.workflow.subprocess.Popen',return_value=process),patch('baseline.workflow.os.killpg') as kill:
                with self.assertRaises(subprocess.TimeoutExpired):workflow(store,store,1)
            kill.assert_called_once()
            record=json.loads((store/'stage-timings.json').read_text())[0]
            self.assertTrue(record['timeout_or_interruption'])
            self.assertTrue(record['supervisor_child_reaped'])

    def test_incomplete_acquisition_cannot_launch_validation(self):
        with tempfile.TemporaryDirectory() as d:
            store=Path(d);(store/'acquisition-checkpoint.json').write_text('{"verified_this_invocation":2}')
            with patch('baseline.workflow.time.time',return_value=0),patch('baseline.workflow.subprocess.Popen') as popen:
                with self.assertRaises(RuntimeError):workflow(store,store,1)
            popen.assert_not_called()
