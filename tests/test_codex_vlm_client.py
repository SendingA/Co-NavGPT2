"""SDK bridge contract tests; no network or paid model calls."""
import json
from enum import Enum
from types import SimpleNamespace
from pathlib import Path
import subprocess
import unittest
from unittest import mock

from src.vlm.codex_client import CodexVLMError, assignment_schema, call_worker, decide, validate_assignment


class CodexClientTests(unittest.TestCase):
    def test_real_sdk_enum_shape_is_accepted_and_tool_trials_are_rejected(self):
        from src.vlm.codex_sdk_worker import check_result
        class Status(Enum):
            completed = 'completed'
        value = {'robot_0': 'F0', 'reason': 'visible target'}
        result = SimpleNamespace(status=Status.completed, final_response=json.dumps(value), items=[])
        self.assertEqual(check_result(result, {'num_agents': 1, 'frontier_ids': ['F0']}), value)
        result.items = [SimpleNamespace(type='commandExecution')]
        with self.assertRaisesRegex(RuntimeError, 'Tool activity'):
            check_result(result, {'num_agents': 1, 'frontier_ids': ['F0']})

    def test_rejects_extra_keys_and_out_of_set_assignments(self):
        for value in [{'robot_0': 'F3', 'reason': 'test'}, {'robot_0': 'F0', 'reason': 'test', 'x': 1}]:
            with self.assertRaises(CodexVLMError):
                validate_assignment(value, 1, ['F0'])
        with self.assertRaises(ValueError):
            assignment_schema(0, ['F0'])
        self.assertEqual(assignment_schema(2, ['F0', 'F1'])['properties']['robot_1']['enum'], ['F0', 'F1'])

    def test_bridge_uses_stdin_and_removes_api_key_environment(self):
        proc = mock.Mock(returncode=0)
        proc.communicate.return_value = ('{"ok":true}', '')
        request = {'prompt': 'literal $(echo example) `echo example`\nnext line'}
        with mock.patch('src.vlm.codex_client.subprocess.Popen', return_value=proc) as popen, mock.patch.dict('os.environ', {'OPENAI_API_KEY': 'test-not-a-key', 'CODEX_API_KEY': 'test-not-a-key'}):
            result = call_worker(request, sdk_python='/usr/bin/python3')
        self.assertTrue(result['ok'])
        self.assertIsInstance(popen.call_args.args[0], list)
        self.assertNotIn('shell', popen.call_args.kwargs)
        self.assertNotIn('OPENAI_API_KEY', popen.call_args.kwargs['env'])
        self.assertNotIn('CODEX_API_KEY', popen.call_args.kwargs['env'])
        self.assertEqual(json.loads(proc.communicate.call_args.args[0]), request)

    def test_timeout_terminates_process_group_and_never_returns_fallback(self):
        proc = mock.Mock(pid=12345)
        proc.communicate.side_effect = [subprocess.TimeoutExpired('worker', 1), ('', '')]
        with mock.patch('src.vlm.codex_client.subprocess.Popen', return_value=proc), mock.patch('src.vlm.codex_client.os.killpg') as kill:
            with self.assertRaisesRegex(CodexVLMError, 'timed out'):
                call_worker({}, sdk_python='/usr/bin/python3', timeout=1)
        kill.assert_called_once()

    def test_decide_revalidates_worker_response(self):
        with mock.patch('src.vlm.codex_client.call_worker', return_value={'ok': True, 'decision': {'robot_0': 'F99', 'reason': 'bad'}}):
            with self.assertRaises(CodexVLMError):
                decide(prompt='Find chair', images=['data:image/png;base64,AA=='], num_agents=1, frontier_ids=['F0'])


if __name__ == '__main__':
    unittest.main()
