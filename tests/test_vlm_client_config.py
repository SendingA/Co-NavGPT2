"""Offline shared-client integration tests, with no real credential reads."""
from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


FIXTURE_KEY = "offline-client-fixture-key-0123456789abcdef"
FIXTURE_BASE_URL = "https://vlm.example.invalid/v1"
FIXTURE_MODEL = "offline-vision-fixture-model"
_MISSING = object()


class VLMClientConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / "empty.env"
            env_file.write_text("", encoding="utf-8")
            with (
                mock.patch.object(sys, "argv", ["test_vlm_client_config"]),
                mock.patch.dict(os.environ, {"CONAV_VLM_ENV_FILE": str(env_file)}, clear=True),
                mock.patch("socket.socket.connect", side_effect=AssertionError("network prohibited")),
            ):
                cls.chat_utils = importlib.import_module("utils.chat_utils")

    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        env_file = self.root / "empty.env"
        env_file.write_text("", encoding="utf-8")
        environment = {
            "CONAV_VLM_ENV_FILE": str(env_file),
            "OPENAI_API_KEY": FIXTURE_KEY,
            "OPENAI_BASE_URL": FIXTURE_BASE_URL,
            "CONAV_VLM_MODEL": FIXTURE_MODEL,
            "CONAV_VLM_TIMEOUT_SECONDS": "17.5",
        }
        for patch in (
            mock.patch.dict(os.environ, environment, clear=True),
            mock.patch.object(self.chat_utils.args, "dump_location", str(self.root)),
            mock.patch("socket.socket.connect", side_effect=AssertionError("network prohibited")),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.status_path = self.root / "logs" / "gpt" / "gpt_response_status.jsonl"
        previous = self.chat_utils.__dict__.pop("_openai_client", _MISSING)
        self.addCleanup(self._restore_client, previous)

    def _restore_client(self, previous):
        self.chat_utils.__dict__.pop("_openai_client", None)
        if previous is not _MISSING:
            self.chat_utils._openai_client = previous

    def _statuses(self):
        return [json.loads(line) for line in self.status_path.read_text(encoding="utf-8").splitlines()]

    def test_constructor_settings_and_singleton_reuse(self):
        fake_client = SimpleNamespace()
        with mock.patch.object(self.chat_utils, "OpenAI", return_value=fake_client) as constructor:
            first = self.chat_utils._get_openai_client()
            second = self.chat_utils._get_openai_client()
        self.assertIs(first, fake_client)
        self.assertIs(second, first)
        constructor.assert_called_once_with(
            api_key=FIXTURE_KEY, base_url=FIXTURE_BASE_URL, timeout=17.5, max_retries=0
        )

    def test_request_and_status_use_configured_model_and_endpoint_with_strict_schema(self):
        payload = {"robot_0": "frontier_2", "robot_1": "frontier_0", "reason": "offline fixture"}
        response = SimpleNamespace(
            id="chatcmpl-fixture", _request_id="request-fixture", model="offline-server-model",
            created=0, system_fingerprint=None, service_tier=None, usage=None,
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
                content=json.dumps(payload), refusal=None, tool_calls=None
            ))],
        )
        completions = SimpleNamespace(create=mock.Mock(return_value=response))
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        with (
            mock.patch.object(self.chat_utils, "OpenAI", return_value=fake_client) as constructor,
            redirect_stdout(io.StringIO()),
        ):
            result = self.chat_utils.chat_with_gpt4v([], num_agents=2, num_frontiers=3)
        self.assertEqual(result, payload)
        completions.create.assert_called_once()
        request = completions.create.call_args.kwargs
        self.assertEqual(request["model"], FIXTURE_MODEL)
        response_format = request["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertIs(response_format["json_schema"]["strict"], True)
        schema = response_format["json_schema"]["schema"]
        self.assertIs(schema["additionalProperties"], False)
        self.assertEqual(schema["required"], ["robot_0", "robot_1", "reason"])
        self.assertEqual(schema["properties"]["robot_0"]["enum"], ["frontier_0", "frontier_1", "frontier_2"])
        statuses = self._statuses()
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0]["outcome"], "valid")
        self.assertEqual(statuses[0]["model_requested"], request["model"])
        self.assertEqual(statuses[0]["base_url"], constructor.call_args.kwargs["base_url"])
        self.assertEqual(statuses[0]["base_url"], FIXTURE_BASE_URL)

    def test_api_error_key_is_redacted_from_status_jsonl(self):
        import httpx
        from utils.global_planners.errors import GPTResponseError

        error = self.chat_utils.openai.APIConnectionError(
            message=f"offline transport failure, credential={FIXTURE_KEY}",
            request=httpx.Request("POST", FIXTURE_BASE_URL + "/chat/completions"),
        )
        completions = SimpleNamespace(create=mock.Mock(side_effect=error))
        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        output = io.StringIO()
        with (
            mock.patch.object(self.chat_utils, "OpenAI", return_value=fake_client),
            mock.patch.object(self.chat_utils, "GPT_MAX_ATTEMPTS", 1),
            mock.patch.object(self.chat_utils.time, "sleep"),
            redirect_stdout(output),
            self.assertRaises(GPTResponseError),
        ):
            self.chat_utils.chat_with_gpt4v([], num_agents=2, num_frontiers=3)
        completions.create.assert_called_once()
        logged = self.status_path.read_text(encoding="utf-8")
        self.assertNotIn(FIXTURE_KEY, logged)
        self.assertNotIn(FIXTURE_KEY, output.getvalue())
        self.assertIn("offline transport failure", logged)
        self.assertTrue(self._statuses())


class VLMConfigImportTests(unittest.TestCase):
    def test_non_gpt_import_requires_no_credentials_sdk_or_network(self):
        script = '''
import importlib.abc
import os
from pathlib import Path
import sys
from unittest import mock

class RejectOptionalDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'openai', 'requests', 'torch', 'habitat_sim'}:
            raise AssertionError('optional dependency imported: ' + fullname)
        return None

sys.meta_path.insert(0, RejectOptionalDependencies())
original_environment = dict(os.environ)
with (
    mock.patch.object(Path, 'read_text', side_effect=AssertionError('configuration read')),
    mock.patch.object(Path, 'open', side_effect=AssertionError('configuration read')),
    mock.patch('builtins.open', side_effect=AssertionError('configuration read')),
    mock.patch('socket.create_connection', side_effect=AssertionError('network call')),
    mock.patch('socket.socket.connect', side_effect=AssertionError('network call')),
):
    from utils import vlm_config
assert dict(os.environ) == original_environment
assert 'OPENAI_API_KEY' not in os.environ
assert 'openai' not in sys.modules
assert callable(vlm_config.get_vlm_settings)
print('offline-config-import-ok')
'''
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / "empty.env"
            env_file.write_text("", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=Path(__file__).resolve().parents[1],
                env={"CONAV_VLM_ENV_FILE": str(env_file)},
                capture_output=True, text=True, timeout=30, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "offline-config-import-ok")


if __name__ == "__main__":
    unittest.main()
