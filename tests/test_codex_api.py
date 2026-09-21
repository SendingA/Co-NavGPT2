"""Provider-key SDK bridge: no live network calls."""
import json
import subprocess
import unittest
from unittest import mock

from src.vlm.compatible_api import APIConfig, CompatibleAPIError
from src.vlm.codex_api import request_assignment
from src.vlm.codex_api_worker import provider_overrides


class CodexAPIClientTests(unittest.TestCase):
    def call(self, proc, **kwargs):
        with mock.patch('src.vlm.codex_api.read_api_key', return_value='test-private-key'), \
             mock.patch('src.vlm.codex_api.subprocess.Popen', return_value=proc) as popen:
            result = request_assignment([{'role':'user','content':'Choose F0'}],
                config=APIConfig(model='test-model', **kwargs), num_agents=1,
                frontier_ids=['F0'], sdk_python='/usr/bin/python3')
        return result, popen

    def test_key_uses_environment_and_response_is_validated(self):
        proc=mock.Mock(returncode=0)
        proc.communicate.return_value=(json.dumps({'ok':True,'decision':{'robot_0':'F0','reason':'test'}}),'')
        result,popen=self.call(proc)
        self.assertEqual(result['backend'],'codex_api')
        self.assertEqual(popen.call_args.kwargs['env']['VLM_CODEX_PROVIDER_KEY'],'test-private-key')
        self.assertNotIn('OPENAI_API_KEY',popen.call_args.kwargs['env'])
        self.assertNotIn('CODEX_API_KEY',popen.call_args.kwargs['env'])
        self.assertNotIn('test-private-key',proc.communicate.call_args.args[0])
        self.assertNotIn('test-private-key',json.dumps(result))

    def test_bad_output_and_credential_echo_fail_closed(self):
        for output in ['invalid','[]',json.dumps({'ok':True,'decision':{'robot_0':'F9','reason':'test'}}),
                       json.dumps({'ok':True,'decision':{'robot_0':'F0','reason':'test-private-key'}})]:
            proc=mock.Mock(returncode=0);proc.communicate.return_value=(output,'')
            with self.subTest(output=output),self.assertRaises(CompatibleAPIError):self.call(proc)

    def test_timeout_kills_entire_worker_group(self):
        proc=mock.Mock(pid=123)
        proc.communicate.side_effect=[subprocess.TimeoutExpired('worker',1),('','')]
        with mock.patch('src.vlm.codex_api.os.killpg') as kill:
            with self.assertRaisesRegex(CompatibleAPIError,'timed out'):self.call(proc,timeout=1)
        kill.assert_called_once()

    def test_provider_never_uses_chatgpt_auth_or_secret_config(self):
        overrides=provider_overrides({'model':'example','base_url':'https://example.com/v1'})
        self.assertIn('model_providers.navigation_vlm.requires_openai_auth=false',overrides)
        self.assertIn('model_providers.navigation_vlm.env_key="VLM_CODEX_PROVIDER_KEY"',overrides)
        self.assertIn('features.shell_tool=false',overrides)
        self.assertIn('features.multi_agent=false',overrides)
        self.assertIn('web_search="disabled"',overrides)


if __name__=='__main__':unittest.main()
