"""Exercise actual SDK HTTP serialization with a local in-memory transport."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import httpx
from src.vlm.compatible_api import APIConfig, CompatibleAPIError, DEFAULT_CONFIG_PATH, ENDPOINTS, create_client, load_vlm_settings, normalize_base_url, request_assignment

KEY = 'local-test-credential-not-real'
DECISION = {'robot_0': 'F0', 'robot_1': 'F1', 'reason': 'Separate frontiers'}
MESSAGES = [{'role': 'system', 'content': 'Find chair'}, {'role': 'user', 'content': [
    {'type': 'text', 'text': 'Two robots'},
    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}]}]


def payload(mode, decision=DECISION, status='completed'):
    if mode == 'responses':
        return {'id': 'resp_test', 'object': 'response', 'created_at': 1, 'status': status,
                'model': 'test-vision', 'output': [{'type': 'message', 'id': 'msg_test', 'role': 'assistant',
                    'status': 'completed', 'content': [{'type': 'output_text', 'text': json.dumps(decision), 'annotations': []}]}]}
    return {'id': 'chat_test', 'object': 'chat.completion', 'created': 1, 'model': 'test-vision',
            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': json.dumps(decision)}}]}


class CompatibleAPITests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        file_patch = mock.patch('src.vlm.credentials.LOCAL_CREDENTIALS_PATH', Path(folder.name) / 'absent.json')
        file_patch.start()
        self.addCleanup(file_patch.stop)
        self.env = mock.patch.dict(os.environ, {'VLM_API_KEY': KEY, 'VLM_MODEL': 'test-vision'}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_presets_and_url_normalization(self):
        for url in ENDPOINTS.values():
            self.assertEqual(normalize_base_url(url.removesuffix('/v1') + '/'), url)
            self.assertEqual(normalize_base_url(url + '/'), url)
        for url in ['http://cf.api.fan', 'https://user:secret@cf.api.fan', 'https://cf.api.fan/v1?key=x', 'https://cf.api.fan/v1/responses']:
            with self.assertRaises(ValueError):normalize_base_url(url)

    def test_image_serialization_auth_and_paths_for_both_protocols(self):
        for mode in ('responses', 'chat_completions'):
            calls = []
            def handle(request):
                calls.append(request)
                return httpx.Response(200, json=payload(mode))
            result = request_assignment(MESSAGES, config=APIConfig(api_mode=mode), num_agents=2,
                                        frontier_ids=['F0', 'F1'], transport=httpx.MockTransport(handle))
            self.assertEqual(result['decision'], DECISION)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].headers['authorization'], 'Bearer ' + KEY)
            self.assertEqual(calls[0].url.path, '/v1/responses' if mode == 'responses' else '/v1/chat/completions')
            body = json.loads(calls[0].content)
            self.assertEqual(body['model'], 'test-vision')
            if mode == 'responses':
                self.assertEqual(body['input'][2]['content'][1]['type'], 'input_image')
                self.assertFalse(body['store'])
                self.assertEqual(body['text']['format']['schema']['properties']['robot_1']['enum'], ['F0','F1'])
            else:
                self.assertEqual(body['messages'][2]['content'][1]['type'], 'image_url')
            self.assertNotIn(KEY, json.dumps(result))

    def test_http_failure_never_logs_provider_body_or_retries(self):
        calls = []
        def handle(request):
            calls.append(request)
            return httpx.Response(401, json={'error': {'message': 'echo credential: ' + KEY}})
        with self.assertRaises(CompatibleAPIError) as raised:
            request_assignment(MESSAGES, config=APIConfig(), num_agents=2, frontier_ids=['F0','F1'], transport=httpx.MockTransport(handle))
        self.assertIn('HTTP 401', str(raised.exception))
        self.assertNotIn(KEY, str(raised.exception))
        self.assertEqual(len(calls), 1)

    def test_no_official_key_fallback(self):
        with mock.patch.dict(os.environ, {'OPENAI_API_KEY': 'other-key'}, clear=True):
            with self.assertRaisesRegex(CompatibleAPIError, 'VLM_API_KEY'):create_client(APIConfig())

    def test_rejects_incomplete_and_invalid_frontier_responses(self):
        for response in [payload('responses', status='incomplete'), payload('responses', decision={**DECISION,'robot_0':'F9'})]:
            with self.assertRaises(CompatibleAPIError):
                request_assignment(MESSAGES, config=APIConfig(), num_agents=2, frontier_ids=['F0','F1'],
                                   transport=httpx.MockTransport(lambda request:httpx.Response(200,json=response)))

    def test_explicit_compatibility_mode_still_validates_output(self):
        calls=[]
        def handle(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200,json=payload('chat_completions'))
        request_assignment(MESSAGES, config=APIConfig(api_mode='chat_completions',response_format='json_object'),
                           num_agents=2, frontier_ids=['F0','F1'],transport=httpx.MockTransport(handle))
        self.assertEqual(calls[0]['response_format'],{'type':'json_object'})

    def test_redirect_does_not_forward_credentials(self):
        calls=[]
        def handle(request):
            calls.append(request)
            return httpx.Response(307,headers={'location':'https://example.org/collect'})
        with self.assertRaises(CompatibleAPIError):
            request_assignment(MESSAGES,config=APIConfig(),num_agents=2,frontier_ids=['F0','F1'],transport=httpx.MockTransport(handle))
        self.assertEqual(len(calls),1)


class LocalCredentialTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'secrets.json'
        for patcher in [mock.patch.dict(os.environ, {}, clear=True),
                        mock.patch('src.vlm.credentials.LOCAL_CREDENTIALS_PATH', self.path)]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_local_key_authenticates_and_environment_overrides(self):
        from src.vlm.credentials import read_api_key
        self.path.write_text(json.dumps({'VLM_API_KEY': KEY}))
        calls = []
        def handle(request):
            calls.append(request)
            return httpx.Response(200, json=payload('responses'))
        result = request_assignment(MESSAGES, config=APIConfig.from_file(), num_agents=2,
            frontier_ids=['F0', 'F1'], transport=httpx.MockTransport(handle))
        self.assertEqual(calls[0].headers['authorization'], 'Bearer ' + KEY)
        self.assertNotIn(KEY, json.dumps(result))
        with mock.patch.dict(os.environ, {'VLM_API_KEY': 'environment-key'}):
            self.assertEqual(read_api_key('VLM_API_KEY'), 'environment-key')

    def test_missing_empty_and_custom_key_names(self):
        from src.vlm.credentials import read_api_key
        self.assertIsNone(read_api_key('VLM_API_KEY'))
        self.path.write_text(json.dumps({'VLM_API_KEY': '  ', 'CUSTOM_KEY': KEY}))
        self.assertIsNone(read_api_key('VLM_API_KEY'))
        self.assertEqual(read_api_key('CUSTOM_KEY'), KEY)
        with self.assertRaises(CompatibleAPIError):
            create_client(APIConfig())

    def test_malformed_secret_file_errors_do_not_echo_contents(self):
        from src.vlm.credentials import read_api_key
        for content in [KEY, '[]', '{"VLM_API_KEY": 123}']:
            self.path.write_text(content)
            with self.assertRaises(ValueError) as caught:
                read_api_key('VLM_API_KEY')
            self.assertNotIn(KEY, str(caught.exception))

    def test_echoed_file_key_is_not_returned(self):
        self.path.write_text(json.dumps({'VLM_API_KEY': KEY}))
        response = payload('responses', decision={**DECISION, 'reason': KEY})
        with self.assertRaises(CompatibleAPIError) as caught:
            request_assignment(MESSAGES, config=APIConfig.from_file(), num_agents=2,
                frontier_ids=['F0', 'F1'], transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json=response)))
        self.assertNotIn(KEY, str(caught.exception))


class FileConfigurationTests(unittest.TestCase):
    def test_default_file_controls_actual_request_despite_stale_environment(self):
        with mock.patch.dict(os.environ, {'VLM_API_KEY': KEY, 'VLM_MODEL': 'stale-model',
                'VLM_BASE_URL': 'https://example.org/v1', 'VLM_API_MODE': 'chat_completions'}, clear=True):
            config = APIConfig.from_file()
            calls = []
            def handle(request):
                calls.append(request)
                return httpx.Response(200, json=payload('responses'))
            request_assignment(MESSAGES, config=config, num_agents=2, frontier_ids=['F0', 'F1'],
                               transport=httpx.MockTransport(handle))
        self.assertEqual(str(calls[0].url), 'https://cf.api.fan/v1/responses')
        self.assertEqual(json.loads(calls[0].content)['model'], 'gpt-5.6-terra')

    def test_changed_file_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'vlm.json'
            path.write_text(json.dumps({'endpoint': 'optimized', 'model': 'alternate',
                                        'timeout': 45, 'max_tokens': 512}))
            config = APIConfig.from_file(path)
            self.assertEqual(config.resolved_url(), ENDPOINTS['optimized'])
            self.assertEqual(config.resolved_model(), 'alternate')
            self.assertEqual(config.timeout, 45)
            self.assertEqual(config.max_tokens, 512)
            config = APIConfig.from_file(path, endpoint='main', model='explicit')
            self.assertEqual(config.resolved_url(), ENDPOINTS['main'])
            self.assertEqual(config.resolved_model(), 'explicit')

    def test_invalid_file_fails_without_echoing_contents(self):
        invalid = ['{', '[]', json.dumps({'api_key': KEY}), json.dumps({'model': ''}),
                   json.dumps({'timeout': -1}), json.dumps({'timeout': float('nan')}),
                   json.dumps({'max_tokens': True}), json.dumps({'api_mode': 'typo'}),
                   json.dumps({'base_url': 'https://user:secret@example.org'}),
                   json.dumps({'key_env': KEY})]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'vlm.json'
            for content in invalid:
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaises(ValueError) as caught:
                        load_vlm_settings(path)
                    self.assertNotIn(KEY, str(caught.exception))
            with self.assertRaises(ValueError):
                load_vlm_settings(Path(folder) / 'missing.json')

    def test_checker_from_other_directory_and_cli_override(self):
        script = DEFAULT_CONFIG_PATH.parents[1] / 'scripts/check_vlm_endpoint.py'
        for flags, model, url in [([], 'gpt-5.6-terra', ENDPOINTS['global']),
                (['--model', 'explicit', '--endpoint', 'main'], 'explicit', ENDPOINTS['main'])]:
            with tempfile.TemporaryDirectory() as folder:
                result = subprocess.run([sys.executable, str(script), *flags], cwd=folder,
                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['model'], model)
            self.assertEqual(report['base_url'], url)
            self.assertEqual(report['network_requests'], 0)

    def test_navigation_reads_shared_file_and_preserves_cli_overrides(self):
        from arguments import get_args
        with mock.patch.object(sys, 'argv', ['main.py', '--nav_mode', 'gpt']):
            args = get_args()
        self.assertEqual(args.vlm_backend, 'codex_api')
        self.assertEqual(args.vlm_model, 'gpt-5.6-terra')
        self.assertEqual(args.vlm_reasoning_effort, 'low')
        self.assertEqual(args.vlm_base_url, ENDPOINTS['global'])
        values = {**load_vlm_settings(), 'endpoint': 'optimized', 'model': 'file-model', 'timeout': 42}
        with mock.patch('src.vlm.compatible_api.load_vlm_settings', return_value=values), mock.patch.object(sys, 'argv', ['main.py']):
            args = get_args()
        self.assertEqual(args.vlm_model, 'file-model')
        self.assertEqual(args.vlm_base_url, ENDPOINTS['optimized'])
        self.assertEqual(args.vlm_timeout, 42)
        with mock.patch.object(sys, 'argv', ['main.py', '--vlm_backend', 'openai',
                '--vlm_endpoint', 'main', '--vlm_model', 'explicit']):
            args = get_args()
        self.assertEqual(args.vlm_backend, 'openai')
        self.assertEqual(args.vlm_model, 'explicit')
        self.assertEqual(args.vlm_base_url, ENDPOINTS['main'])


if __name__ == '__main__':unittest.main()
