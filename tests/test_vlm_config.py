"""Offline VLM configuration regressions; never read real credential files."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, is_dataclass
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from utils import vlm_config
from utils.vlm_config import (
    VLMConfigurationError,
    get_vlm_settings,
    load_vlm_environment,
    redact_vlm_secrets,
)


# Deliberately synthetic fixtures, not credentials or valid service endpoints.
_FIXTURE_KEY = "offline-fixture-key-0123456789abcdef"
_FIXTURE_BASE_URL = "https://vlm.example.invalid/v1"


class VLMConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.env_file = self.root / "fixture.env"
        self.env_file.write_text("", encoding="utf-8")

    def write_environment(self, contents: str) -> Path:
        self.env_file.write_text(contents, encoding="utf-8")
        return self.env_file

    def settings(self, environ=None, **kwargs):
        values = {"OPENAI_API_KEY": _FIXTURE_KEY}
        if environ is not None:
            values.update(environ)
        return get_vlm_settings(
            env_file=self.env_file,
            environ=values,
            **kwargs,
        )

    def test_configuration_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(VLMConfigurationError, ValueError))

    def test_loads_only_allowlisted_values_with_export_quotes_and_comments(self) -> None:
        self.write_environment(
            "# offline fixture\n"
            "export OPENAI_API_KEY='fixture key # literal'\n"
            'OPENAI_BASE_URL="https://vlm.example.invalid" # base comment\n'
            "CONAV_VLM_MODEL=fixture-model # model comment\n"
            "CONAV_VLM_TIMEOUT_SECONDS=12.5\n"
            "export CONAV_VLM_API='responses'\n"
            'CONAV_VLM_REASONING_EFFORT="low" # reasoning comment\n'
            "CONAV_VLM_MAX_OUTPUT_TOKENS=512\n"
            "UNRELATED_SETTING=must-not-be-loaded\n"
            "CONAV_VLM_ENV_FILE=/must/not/be/loaded\n"
        )
        environ = {}

        selected_path = load_vlm_environment(self.env_file, environ=environ)

        self.assertEqual(selected_path, self.env_file)
        self.assertEqual(
            environ,
            {
                "OPENAI_API_KEY": "fixture key # literal",
                "OPENAI_BASE_URL": "https://vlm.example.invalid",
                "CONAV_VLM_MODEL": "fixture-model",
                "CONAV_VLM_TIMEOUT_SECONDS": "12.5",
                "CONAV_VLM_API": "responses",
                "CONAV_VLM_REASONING_EFFORT": "low",
                "CONAV_VLM_MAX_OUTPUT_TOKENS": "512",
            },
        )

    def test_existing_environment_values_take_precedence_over_file(self) -> None:
        self.write_environment(
            "OPENAI_API_KEY=file-fixture-key\n"
            "OPENAI_BASE_URL=https://file.example.invalid/v1\n"
            "CONAV_VLM_MODEL=file-model\n"
            "CONAV_VLM_TIMEOUT_SECONDS=10\n"
            "CONAV_VLM_API=chat_completions\n"
            "CONAV_VLM_REASONING_EFFORT=low\n"
            "CONAV_VLM_MAX_OUTPUT_TOKENS=300\n"
        )
        environ = {
            "OPENAI_API_KEY": _FIXTURE_KEY,
            "OPENAI_BASE_URL": _FIXTURE_BASE_URL,
            "CONAV_VLM_MODEL": "environment-model",
            "CONAV_VLM_TIMEOUT_SECONDS": "25",
            "CONAV_VLM_API": "responses",
            "CONAV_VLM_REASONING_EFFORT": "high",
            "CONAV_VLM_MAX_OUTPUT_TOKENS": "1024",
            "UNRELATED_SETTING": "preserve-me",
        }
        expected = dict(environ)

        load_vlm_environment(self.env_file, environ=environ)

        self.assertEqual(environ, expected)

    def test_custom_environment_does_not_use_or_modify_process_environment(self) -> None:
        self.write_environment("OPENAI_API_KEY=file-fixture-key\n")
        environ = {}
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "host-fixture-key"}, clear=True):
            original = dict(os.environ)
            load_vlm_environment(self.env_file, environ=environ)
            self.assertEqual(dict(os.environ), original)

        self.assertEqual(environ, {"OPENAI_API_KEY": "file-fixture-key"})

    def test_selects_env_file_from_supplied_environment(self) -> None:
        self.write_environment("CONAV_VLM_MODEL=selected-model\n")
        environ = {"CONAV_VLM_ENV_FILE": str(self.env_file)}

        selected_path = load_vlm_environment(environ=environ)

        self.assertEqual(selected_path, self.env_file)
        self.assertEqual(environ["CONAV_VLM_MODEL"], "selected-model")

    def test_explicit_env_file_overrides_environment_file_selector(self) -> None:
        alternate = self.root / "alternate.env"
        alternate.write_text("CONAV_VLM_MODEL=wrong-model\n", encoding="utf-8")
        self.write_environment("CONAV_VLM_MODEL=explicit-model\n")
        environ = {"CONAV_VLM_ENV_FILE": str(alternate)}

        selected_path = load_vlm_environment(self.env_file, environ=environ)

        self.assertEqual(selected_path, self.env_file)
        self.assertEqual(environ["CONAV_VLM_MODEL"], "explicit-model")

    def test_default_env_file_is_at_project_root_without_reading_it(self) -> None:
        expected = Path(vlm_config.__file__).resolve().parents[1] / ".env.vlm"

        # Intercept both common Path readers and builtin open, so this test
        # cannot read an actual .env.vlm even if the implementation changes.
        with (
            mock.patch.object(Path, "exists", return_value=True),
            mock.patch.object(Path, "is_file", return_value=True),
            mock.patch.object(Path, "read_text", return_value=""),
            mock.patch.object(Path, "open", side_effect=lambda *a, **kw: io.StringIO("")),
            mock.patch("builtins.open", side_effect=lambda *a, **kw: io.StringIO("")),
        ):
            selected_path = load_vlm_environment(environ={})

        self.assertEqual(selected_path, expected)

    def test_missing_default_env_file_keeps_supplied_environment(self) -> None:
        expected = Path(vlm_config.__file__).resolve().parents[1] / ".env.vlm"
        environ = {"CONAV_VLM_MODEL": "existing-model"}

        with (
            mock.patch.object(Path, "exists", return_value=False),
            mock.patch.object(Path, "is_file", return_value=False),
            mock.patch.object(Path, "read_text", side_effect=FileNotFoundError),
            mock.patch.object(Path, "open", side_effect=FileNotFoundError),
            mock.patch("builtins.open", side_effect=FileNotFoundError),
        ):
            selected_path = load_vlm_environment(environ=environ)

        self.assertEqual(selected_path, expected)
        self.assertEqual(environ, {"CONAV_VLM_MODEL": "existing-model"})

    def test_missing_explicit_env_file_raises_configuration_error(self) -> None:
        with self.assertRaises(VLMConfigurationError):
            load_vlm_environment(self.root / "missing.env", environ={})

    def test_loader_does_not_expand_shell_or_environment_expressions(self) -> None:
        literal = '$(printf no-execution)-${OFFLINE_PLACEHOLDER}-`printf no-execution`'
        self.write_environment(f"CONAV_VLM_MODEL='{literal}'\n")
        environ = {"OFFLINE_PLACEHOLDER": "must-not-be-substituted"}

        load_vlm_environment(self.env_file, environ=environ)

        self.assertEqual(environ["CONAV_VLM_MODEL"], literal)

    def test_default_settings_and_key_are_preserved(self) -> None:
        settings = self.settings()

        self.assertEqual(settings.api_key, _FIXTURE_KEY)
        self.assertEqual(settings.base_url, "https://api.openai.com/v1")
        self.assertEqual(settings.model, "gpt-4o")
        self.assertEqual(settings.timeout_seconds, 60)
        self.assertEqual(settings.api_mode, "chat_completions")
        self.assertIsNone(settings.reasoning_effort)
        self.assertEqual(settings.max_output_tokens, 300)

    def test_settings_load_configuration_from_explicit_file(self) -> None:
        self.write_environment(
            f"OPENAI_API_KEY={_FIXTURE_KEY}\n"
            f"OPENAI_BASE_URL={_FIXTURE_BASE_URL}\n"
            "CONAV_VLM_MODEL=fixture-vision-model\n"
            "CONAV_VLM_TIMEOUT_SECONDS=12.5\n"
            "CONAV_VLM_API=responses\n"
            "CONAV_VLM_REASONING_EFFORT=high\n"
            "CONAV_VLM_MAX_OUTPUT_TOKENS=1024\n"
        )

        settings = get_vlm_settings(env_file=self.env_file, environ={})

        self.assertEqual(settings.api_key, _FIXTURE_KEY)
        self.assertEqual(settings.base_url, _FIXTURE_BASE_URL)
        self.assertEqual(settings.model, "fixture-vision-model")
        self.assertEqual(settings.timeout_seconds, 12.5)
        self.assertEqual(settings.api_mode, "responses")
        self.assertEqual(settings.reasoning_effort, "high")
        self.assertEqual(settings.max_output_tokens, 1024)

    def test_api_mode_accepts_supported_protocols(self) -> None:
        for api_mode in ("chat_completions", "responses"):
            with self.subTest(api_mode=api_mode):
                settings = self.settings({"CONAV_VLM_API": api_mode})
                self.assertEqual(settings.api_mode, api_mode)

    def test_api_mode_rejects_unsupported_protocols(self) -> None:
        for api_mode in ("chat", "response", "completions", "unsupported"):
            with self.subTest(api_mode=api_mode):
                with self.assertRaises(VLMConfigurationError) as caught:
                    self.settings({"CONAV_VLM_API": api_mode})
                self.assertNotIn(_FIXTURE_KEY, str(caught.exception))

    def test_reasoning_effort_accepts_supported_levels(self) -> None:
        for effort in ("none", "low", "medium", "high", "xhigh", "max"):
            with self.subTest(effort=effort):
                settings = self.settings({"CONAV_VLM_REASONING_EFFORT": effort})
                self.assertEqual(settings.reasoning_effort, effort)

    def test_empty_reasoning_effort_is_unspecified(self) -> None:
        for effort in ("", "   "):
            with self.subTest(effort=effort):
                settings = self.settings({"CONAV_VLM_REASONING_EFFORT": effort})
                self.assertIsNone(settings.reasoning_effort)

    def test_reasoning_effort_rejects_unsupported_levels(self) -> None:
        for effort in ("minimal", "off", "auto", "ultra", "invalid"):
            with self.subTest(effort=effort):
                with self.assertRaises(VLMConfigurationError) as caught:
                    self.settings({"CONAV_VLM_REASONING_EFFORT": effort})
                self.assertNotIn(_FIXTURE_KEY, str(caught.exception))

    def test_gpt_6_1_sol_rejects_none_reasoning_in_both_api_modes(self) -> None:
        for api_mode in ("chat_completions", "responses"):
            with self.subTest(api_mode=api_mode):
                with self.assertRaises(VLMConfigurationError) as caught:
                    self.settings({
                        "CONAV_VLM_MODEL": "gpt-6.1-sol",
                        "CONAV_VLM_API": api_mode,
                        "CONAV_VLM_REASONING_EFFORT": "none",
                    })
                self.assertNotIn(_FIXTURE_KEY, str(caught.exception))

    def test_gpt_6_1_sol_accepts_unspecified_or_enabled_reasoning(self) -> None:
        for effort in (None, "low", "medium", "high", "xhigh", "max"):
            with self.subTest(effort=effort):
                environ = {
                    "CONAV_VLM_MODEL": "gpt-6.1-sol",
                    "CONAV_VLM_API": "responses",
                }
                if effort is not None:
                    environ["CONAV_VLM_REASONING_EFFORT"] = effort
                self.assertEqual(self.settings(environ).reasoning_effort, effort)

    def test_max_output_tokens_accepts_positive_integers(self) -> None:
        for value in ("1", "300", "1024"):
            with self.subTest(value=value):
                settings = self.settings({"CONAV_VLM_MAX_OUTPUT_TOKENS": value})
                self.assertIsInstance(settings.max_output_tokens, int)
                self.assertEqual(settings.max_output_tokens, int(value))

    def test_max_output_tokens_rejects_nonpositive_or_noninteger_values(self) -> None:
        for value in ("0", "-1", "1.5", "300.0", "nan", "inf", "invalid"):
            with self.subTest(value=value):
                with self.assertRaises(VLMConfigurationError) as caught:
                    self.settings({"CONAV_VLM_MAX_OUTPUT_TOKENS": value})
                self.assertNotIn(_FIXTURE_KEY, str(caught.exception))

    def test_settings_are_frozen_and_repr_omits_key(self) -> None:
        settings = self.settings()

        self.assertTrue(is_dataclass(settings))
        self.assertNotIn(_FIXTURE_KEY, repr(settings))
        with self.assertRaises(FrozenInstanceError):
            settings.model = "cannot-change"

    def test_missing_required_key_has_actionable_nonsecret_error(self) -> None:
        with self.assertRaises(VLMConfigurationError) as caught:
            get_vlm_settings(env_file=self.env_file, environ={})

        self.assertIn("OPENAI_API_KEY", str(caught.exception))
        self.assertNotIn(_FIXTURE_KEY, str(caught.exception))

    def test_key_is_optional_when_explicitly_requested(self) -> None:
        settings = get_vlm_settings(
            env_file=self.env_file, environ={}, require_api_key=False
        )

        self.assertFalse(settings.api_key)
        self.assertEqual(settings.model, "gpt-4o")

    def test_https_root_urls_receive_v1_suffix(self) -> None:
        for url in ("https://vlm.example.invalid", "https://vlm.example.invalid/"):
            with self.subTest(url=url):
                settings = self.settings({"OPENAI_BASE_URL": url})
                self.assertEqual(settings.base_url, _FIXTURE_BASE_URL)

    def test_existing_https_api_paths_are_preserved(self) -> None:
        for url in (_FIXTURE_BASE_URL, "https://vlm.example.invalid/proxy/v1"):
            with self.subTest(url=url):
                settings = self.settings({"OPENAI_BASE_URL": url})
                self.assertEqual(settings.base_url, url)

    def test_loopback_http_endpoints_are_allowed(self) -> None:
        for host in ("localhost", "127.0.0.1", "[::1]"):
            with self.subTest(host=host):
                settings = self.settings({"OPENAI_BASE_URL": f"http://{host}:8080"})
                self.assertEqual(settings.base_url, f"http://{host}:8080/v1")

    def test_insecure_remote_or_non_http_urls_are_rejected(self) -> None:
        for url in (
            "http://vlm.example.invalid/v1",
            "http://localhost.example.invalid/v1",
            "ftp://vlm.example.invalid/v1",
            "file:///tmp/offline-fixture",
            "vlm.example.invalid/v1",
        ):
            with self.subTest(url=url):
                with self.assertRaises(VLMConfigurationError):
                    self.settings({"OPENAI_BASE_URL": url})

    def test_url_credentials_queries_and_fragments_are_rejected_without_echo(self) -> None:
        marker = "offline-sensitive-url-value-0123456789"
        for url in (
            f"https://user:{marker}@vlm.example.invalid/v1",
            f"https://{marker}@vlm.example.invalid/v1",
            f"https://vlm.example.invalid/v1?token={marker}",
            f"https://vlm.example.invalid/v1#{marker}",
        ):
            with self.subTest(url_kind=url.split(":", 1)[0]):
                with self.assertRaises(VLMConfigurationError) as caught:
                    self.settings({"OPENAI_BASE_URL": url})
                self.assertNotIn(marker, str(caught.exception))
                self.assertNotIn(_FIXTURE_KEY, str(caught.exception))

    def test_timeout_accepts_positive_finite_floats(self) -> None:
        for value in ("0.25", "120", "1e2"):
            with self.subTest(value=value):
                settings = self.settings({"CONAV_VLM_TIMEOUT_SECONDS": value})
                self.assertEqual(settings.timeout_seconds, float(value))

    def test_timeout_rejects_nonpositive_nonfinite_or_nonnumeric_values(self) -> None:
        for value in ("0", "-0.5", "nan", "NaN", "inf", "-inf", "invalid"):
            with self.subTest(value=value):
                with self.assertRaises(VLMConfigurationError) as caught:
                    self.settings({"CONAV_VLM_TIMEOUT_SECONDS": value})
                self.assertNotIn(_FIXTURE_KEY, str(caught.exception))


class VLMSecretRedactionTests(unittest.TestCase):
    def test_redacts_raw_and_stripped_configured_keys(self) -> None:
        raw_key = f"  {_FIXTURE_KEY}\t\n"
        message = f"SDK credential={raw_key.strip()}; original credential={raw_key}"

        redacted = redact_vlm_secrets(message, environ={"OPENAI_API_KEY": raw_key})

        self.assertNotIn(raw_key, redacted)
        self.assertNotIn(_FIXTURE_KEY, redacted)
        self.assertIn("SDK credential=", redacted)
        self.assertIn("original credential=", redacted)

    def test_redacts_configured_key_even_without_sk_prefix(self) -> None:
        message = f"Authorization: Bearer {_FIXTURE_KEY}; again {_FIXTURE_KEY}"

        redacted = redact_vlm_secrets(message, environ={"OPENAI_API_KEY": _FIXTURE_KEY})

        self.assertIsInstance(redacted, str)
        self.assertNotIn(_FIXTURE_KEY, redacted)
        self.assertIn("Authorization: Bearer ", redacted)

    def test_redacts_unconfigured_long_sk_tokens(self) -> None:
        for token in ("sk-" + "a" * 48, "sk-proj-" + "b" * 48):
            with self.subTest(prefix=token[:8]):
                redacted = redact_vlm_secrets(f"request failed: {token}", environ={})
                self.assertNotIn(token, redacted)
                self.assertIn("request failed: ", redacted)

    def test_recursively_redacts_dict_and_list_values(self) -> None:
        unknown_key = "sk-" + "c" * 48
        value = {
            "message": f"credential {_FIXTURE_KEY}",
            "nested": [unknown_key, {"detail": _FIXTURE_KEY, "count": 2}],
            "enabled": True,
            "missing": None,
        }

        redacted = redact_vlm_secrets(value, environ={"OPENAI_API_KEY": _FIXTURE_KEY})

        self.assertIsInstance(redacted, dict)
        self.assertIsInstance(redacted["nested"], list)
        self.assertNotIn(_FIXTURE_KEY, repr(redacted))
        self.assertNotIn(unknown_key, repr(redacted))
        self.assertEqual(redacted["nested"][1]["count"], 2)
        self.assertIs(redacted["enabled"], True)
        self.assertIsNone(redacted["missing"])

    def test_safe_text_and_primitive_values_are_unchanged(self) -> None:
        for value in ("ordinary diagnostic message", "", 0, 3.5, False, None):
            with self.subTest(value=value):
                self.assertEqual(redact_vlm_secrets(value, environ={}), value)

    def test_explicit_empty_environment_ignores_process_key(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": _FIXTURE_KEY}, clear=True):
            redacted = redact_vlm_secrets(_FIXTURE_KEY, environ={})

        self.assertEqual(redacted, _FIXTURE_KEY)


if __name__ == "__main__":
    unittest.main()
