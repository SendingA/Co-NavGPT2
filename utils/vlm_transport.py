"""Explicit Chat Completions/Responses transport for frontier assignments.

This module does not load configuration, construct clients, or select alternate
models/endpoints. The caller owns retries and validates the returned JSON.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace


def _field(value, name, default=None):
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _responses_input(messages):
    """Translate the existing image-bearing chat messages without reordering."""
    converted = []
    for message in messages:
        role = _field(message, "role")
        if role not in {"system", "developer", "user", "assistant"}:
            raise ValueError("Unsupported message role for frontier Responses input")
        content = _field(message, "content")
        if isinstance(content, str):
            parts = [{"type": "input_text", "text": content}]
        elif isinstance(content, (list, tuple)):
            parts = []
            for part in content:
                part_type = _field(part, "type")
                if part_type == "text":
                    text = _field(part, "text")
                    if not isinstance(text, str):
                        raise ValueError("Frontier text content must be a string")
                    parts.append({"type": "input_text", "text": text})
                elif part_type == "image_url":
                    image = _field(part, "image_url")
                    image_url = image if isinstance(image, str) else _field(image, "url")
                    if not isinstance(image_url, str) or not image_url:
                        raise ValueError("Frontier image content requires an image URL")
                    image_part = {"type": "input_image", "image_url": image_url}
                    detail = _field(image, "detail")
                    if detail is not None:
                        image_part["detail"] = detail
                    parts.append(image_part)
                else:
                    raise ValueError("Unsupported content type for frontier Responses input")
        else:
            raise ValueError("Frontier message content must be text or a list of parts")
        converted.append({"role": role, "content": parts})
    return converted


def _responses_completion(response):
    """Expose a small chat-compatible view, retaining Responses status metadata.

    A partial or failed response may contain syntactically complete JSON. Never
    expose that as a successful completion: truncation/filtering get their
    established finish reasons; all other non-completed states suppress text.
    """
    texts = []
    refusals = []
    tool_calls = []
    message_statuses = []
    for item in _field(response, "output", None) or []:
        item_type = _field(item, "type")
        if item_type == "message":
            message_statuses.append(_field(item, "status"))
            for part in _field(item, "content", None) or []:
                part_type = _field(part, "type")
                if part_type == "output_text":
                    text = _field(part, "text")
                    if isinstance(text, str):
                        texts.append(text)
                elif part_type == "refusal":
                    refusal = _field(part, "refusal")
                    if isinstance(refusal, str) and refusal:
                        refusals.append(refusal)
        elif isinstance(item_type, str) and item_type.endswith("_call"):
            tool_calls.append(item)

    # The SDK offers output_text as a convenience property. Supporting it also
    # permits lightweight SDK-compatible gateways without duplicating text.
    content = "".join(texts) if texts else _field(response, "output_text")
    if not isinstance(content, str) or not content.strip():
        content = None
    refusal = "\n".join(refusals) or None
    status = _field(response, "status")
    incomplete_details = _field(response, "incomplete_details")
    incomplete_reason = _field(incomplete_details, "reason")
    error = _field(response, "error")

    if status == "incomplete" and incomplete_reason == "max_output_tokens":
        finish_reason = "length"
    elif (
        incomplete_reason == "content_filter"
        or (status == "failed" and _field(error, "code") == "content_filter")
    ):
        finish_reason = "content_filter"
        content = None
    elif status != "completed" or error is not None:
        finish_reason = status or "unknown"
        if status == "completed":
            finish_reason = "failed"
        content = None
    elif any(item_status not in (None, "completed") for item_status in message_statuses):
        finish_reason = "incomplete"
        content = None
    else:
        finish_reason = "stop"

    return SimpleNamespace(
        id=_field(response, "id"),
        _request_id=_field(response, "_request_id"),
        model=_field(response, "model"),
        created=_field(response, "created_at", _field(response, "created")),
        system_fingerprint=_field(response, "system_fingerprint"),
        service_tier=_field(response, "service_tier"),
        usage=_field(response, "usage"),
        status=status,
        response_status=status,
        incomplete_details=incomplete_details,
        error=error,
        api_mode="responses",
        choices=[SimpleNamespace(
            index=0,
            finish_reason=finish_reason,
            message=SimpleNamespace(
                role="assistant",
                content=content,
                refusal=refusal,
                tool_calls=tool_calls or None,
            ),
        )],
    )


def request_frontier_completion(client, settings, messages, response_format):
    """Make exactly one request using the explicitly configured API protocol."""
    api_mode = getattr(settings, "api_mode", "chat_completions")
    max_output_tokens = getattr(settings, "max_output_tokens", 300)
    reasoning_effort = getattr(settings, "reasoning_effort", None)
    if api_mode == "chat_completions":
        kwargs = {
            "model": settings.model,
            "messages": messages,
            "response_format": response_format,
            "max_completion_tokens": max_output_tokens,
        }
        if reasoning_effort is None:
            kwargs["temperature"] = 0.1
        else:
            kwargs["reasoning_effort"] = reasoning_effort
        return client.chat.completions.create(**kwargs)
    if api_mode != "responses":
        raise ValueError("Unsupported VLM API mode; use chat_completions or responses")
    if (
        not isinstance(response_format, Mapping)
        or response_format.get("type") != "json_schema"
        or not isinstance(response_format.get("json_schema"), Mapping)
    ):
        raise ValueError("Frontier Responses requests require a JSON Schema response format")
    kwargs = {
        "model": settings.model,
        "input": _responses_input(messages),
        "text": {"format": {"type": "json_schema", **response_format["json_schema"]}},
        "max_output_tokens": max_output_tokens,
        "store": False,
    }
    if reasoning_effort is not None:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    return _responses_completion(client.responses.create(**kwargs))
