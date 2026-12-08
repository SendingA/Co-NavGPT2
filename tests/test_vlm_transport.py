"""Dependency-free fake-client tests; no SDK, credentials, files, or network."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest import mock

from utils.vlm_transport import request_frontier_completion


ASSIGNMENT = '{"robot_0":"frontier_0","robot_1":"frontier_1","reason":"test"}'
FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "frontier_assignment",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
}
MESSAGES = [
    {"role": "system", "content": "Only output frontier JSON."},
    {"role": "user", "content": [
        {"type": "text", "text": "Assign two robots."},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,RED"}},
        {"type": "text", "text": "The next candidate follows."},
        {"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64,BLUE", "detail": "high",
        }},
    ]},
]


def _settings(mode="responses", effort="low"):
    return SimpleNamespace(
        api_mode=mode, model="gpt-6.1-sol", max_output_tokens=2048,
        reasoning_effort=effort,
    )


def _response(*, status="completed", content=ASSIGNMENT, reason=None):
    output = []
    if content is not None:
        output.append(SimpleNamespace(
            type="message", status="completed", role="assistant",
            content=[SimpleNamespace(type="output_text", text=content)],
        ))
    return SimpleNamespace(
        id="resp-test", _request_id="req-test", model="returned-model",
        created_at=1800000000, status=status, output=output,
        incomplete_details=None if reason is None else SimpleNamespace(reason=reason),
        error=None,
        usage=SimpleNamespace(input_tokens=90, output_tokens=50, total_tokens=140),
        service_tier="default",
    )


def _client(response):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=mock.Mock(return_value=response))),
        responses=SimpleNamespace(create=mock.Mock(return_value=response)),
    )


class VLMTransportTests(unittest.TestCase):
    def test_chat_default_contract_and_response_identity(self):
        original = object()
        client = _client(original)
        result = request_frontier_completion(
            client, _settings("chat_completions", None), MESSAGES, FORMAT,
        )
        self.assertIs(result, original)
        client.responses.create.assert_not_called()
        client.chat.completions.create.assert_called_once_with(
            model="gpt-6.1-sol", messages=MESSAGES, response_format=FORMAT,
            max_completion_tokens=2048, temperature=0.1,
        )

    def test_chat_reasoning_omits_temperature(self):
        client = _client(object())
        request_frontier_completion(client, _settings("chat_completions"), MESSAGES, FORMAT)
        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["reasoning_effort"], "low")
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("max_tokens", kwargs)
        self.assertNotIn("reasoning", kwargs)

    def test_responses_request_preserves_roles_image_order_and_schema(self):
        client = _client(_response())
        messages_before, format_before = deepcopy(MESSAGES), deepcopy(FORMAT)
        request_frontier_completion(client, _settings(), MESSAGES, FORMAT)
        client.chat.completions.create.assert_not_called()
        client.responses.create.assert_called_once()
        kwargs = client.responses.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "gpt-6.1-sol")
        self.assertEqual(kwargs["max_output_tokens"], 2048)
        self.assertEqual(kwargs["reasoning"], {"effort": "low"})
        self.assertIs(kwargs["store"], False)
        self.assertEqual(kwargs["text"]["format"], {"type": "json_schema", **FORMAT["json_schema"]})
        self.assertEqual(kwargs["input"], [
            {"role": "system", "content": [
                {"type": "input_text", "text": "Only output frontier JSON."},
            ]},
            {"role": "user", "content": [
                {"type": "input_text", "text": "Assign two robots."},
                {"type": "input_image", "image_url": "data:image/jpeg;base64,RED"},
                {"type": "input_text", "text": "The next candidate follows."},
                {"type": "input_image", "image_url": "data:image/jpeg;base64,BLUE", "detail": "high"},
            ]},
        ])
        for name in ("temperature", "messages", "response_format", "max_completion_tokens"):
            self.assertNotIn(name, kwargs)
        self.assertEqual(MESSAGES, messages_before)
        self.assertEqual(FORMAT, format_before)

    def test_responses_no_reasoning_does_not_send_temperature(self):
        client = _client(_response())
        request_frontier_completion(client, _settings(effort=None), MESSAGES, FORMAT)
        kwargs = client.responses.create.call_args.kwargs
        self.assertNotIn("reasoning", kwargs)
        self.assertNotIn("temperature", kwargs)

    def test_completed_response_metadata_and_usage_are_preserved(self):
        original = _response()
        result = request_frontier_completion(_client(original), _settings(), MESSAGES, FORMAT)
        self.assertEqual(result.choices[0].message.content, ASSIGNMENT)
        self.assertIsNone(result.choices[0].message.refusal)
        self.assertIsNone(result.choices[0].message.tool_calls)
        self.assertEqual(result.choices[0].finish_reason, "stop")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.response_status, "completed")
        self.assertEqual(result.id, "resp-test")
        self.assertEqual(result._request_id, "req-test")
        self.assertEqual(result.model, "returned-model")
        self.assertEqual(result.created, 1800000000)
        self.assertEqual(result.api_mode, "responses")
        self.assertIs(result.usage, original.usage)

    def test_output_text_fallback_and_no_duplicate_sdk_text(self):
        for output in ([], _response().output):
            with self.subTest(has_output=bool(output)):
                response = _response()
                response.output = output
                response.output_text = ASSIGNMENT
                result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
                self.assertEqual(result.choices[0].message.content, ASSIGNMENT)

    def test_dictionary_response_and_split_text_parts(self):
        response = {
            "status": "completed", "created_at": 12,
            "output": [{"type": "reasoning", "summary": []}, {
                "type": "message", "content": [
                    {"type": "output_text", "text": ASSIGNMENT[:20]},
                    {"type": "output_text", "text": ASSIGNMENT[20:]},
                ],
            }],
        }
        result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
        self.assertEqual(result.choices[0].message.content, ASSIGNMENT)
        self.assertEqual(result.created, 12)

    def test_refusal_is_not_converted_into_text(self):
        response = _response(content=None)
        response.output = [{"type": "message", "content": [
            {"type": "refusal", "refusal": "Cannot provide that assignment."},
        ]}]
        result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
        self.assertIsNone(result.choices[0].message.content)
        self.assertEqual(result.choices[0].message.refusal, "Cannot provide that assignment.")

    def test_truncation_is_length_even_if_text_is_valid_json(self):
        response = _response(status="incomplete", reason="max_output_tokens")
        result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
        self.assertEqual(result.choices[0].finish_reason, "length")
        self.assertEqual(result.status, "incomplete")
        self.assertIs(result.incomplete_details, response.incomplete_details)

    def test_content_filter_is_explicit_and_text_is_suppressed(self):
        response = _response(status="incomplete", reason="content_filter")
        result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
        self.assertEqual(result.choices[0].finish_reason, "content_filter")
        self.assertIsNone(result.choices[0].message.content)

    def test_non_completed_status_never_exposes_residual_json(self):
        for status in ("failed", "cancelled", "queued", "in_progress", "incomplete", None):
            with self.subTest(status=status):
                response = _response(status=status)
                response.output_text = ASSIGNMENT
                result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
                self.assertIsNone(result.choices[0].message.content)
                self.assertNotEqual(result.choices[0].finish_reason, "stop")
                self.assertEqual(result.status, status)

    def test_failed_error_metadata_is_preserved(self):
        response = _response(status="failed")
        response.error = SimpleNamespace(code="server_error", message="upstream failure")
        result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
        self.assertIs(result.error, response.error)
        self.assertIsNone(result.choices[0].message.content)

    def test_completed_but_incomplete_message_or_error_is_not_valid(self):
        for has_error in (False, True):
            with self.subTest(has_error=has_error):
                response = _response()
                if has_error:
                    response.error = {"code": "server_error"}
                else:
                    response.output[0].status = "incomplete"
                result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
                self.assertIsNone(result.choices[0].message.content)
                self.assertNotEqual(result.choices[0].finish_reason, "stop")

    def test_no_output_or_only_reasoning_is_empty_not_successful_json(self):
        for output in ([], [{"type": "reasoning", "summary": []}]):
            with self.subTest(output=output):
                response = _response(content=None)
                response.output = output
                response.output_text = "  "
                result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
                self.assertIsNone(result.choices[0].message.content)

    def test_tool_calls_are_countable_without_becoming_assignment_text(self):
        response = _response(content=None)
        tool_call = {"type": "function_call", "name": "unexpected", "arguments": "{}"}
        response.output = [tool_call]
        result = request_frontier_completion(_client(response), _settings(), MESSAGES, FORMAT)
        self.assertEqual(result.choices[0].message.tool_calls, [tool_call])
        self.assertIsNone(result.choices[0].message.content)

    def test_role_and_image_string_preservation(self):
        client = _client(_response())
        messages = [
            {"role": "developer", "content": "Rule"},
            {"role": "assistant", "content": "Prior turn"},
            {"role": "user", "content": [{"type": "image_url", "image_url": "data:image/jpeg;base64,RED"}]},
        ]
        request_frontier_completion(client, _settings(), messages, FORMAT)
        converted = client.responses.create.call_args.kwargs["input"]
        self.assertEqual([item["role"] for item in converted], ["developer", "assistant", "user"])
        self.assertEqual(converted[-1]["content"][0]["image_url"], "data:image/jpeg;base64,RED")

    def test_unsupported_protocol_or_input_does_not_call_either_api(self):
        cases = [
            (_settings("unknown"), MESSAGES, FORMAT),
            (_settings(), MESSAGES, {"type": "json_object"}),
            (_settings(), [{"role": "tool", "content": "x"}], FORMAT),
            (_settings(), [{"role": "user", "content": [{"type": "audio"}]}], FORMAT),
            (_settings(), [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}], FORMAT),
        ]
        for settings, messages, response_format in cases:
            with self.subTest(mode=settings.api_mode, messages=messages):
                client = _client(_response())
                with self.assertRaises(ValueError):
                    request_frontier_completion(client, settings, messages, response_format)
                client.chat.completions.create.assert_not_called()
                client.responses.create.assert_not_called()

    def test_api_error_is_propagated_without_retry_or_protocol_fallback(self):
        for mode in ("responses", "chat_completions"):
            with self.subTest(mode=mode):
                client = _client(_response())
                selected = client.responses.create if mode == "responses" else client.chat.completions.create
                selected.side_effect = RuntimeError("fake API error")
                with self.assertRaisesRegex(RuntimeError, "fake API error"):
                    request_frontier_completion(client, _settings(mode), MESSAGES, FORMAT)
                selected.assert_called_once()
                other = client.chat.completions.create if mode == "responses" else client.responses.create
                other.assert_not_called()


if __name__ == "__main__":
    unittest.main()
