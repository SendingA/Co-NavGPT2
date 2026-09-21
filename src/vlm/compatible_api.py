"""Third-party OpenAI-compatible image decisions with local credentials."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit, urlunsplit

from src.vlm.codex_client import assignment_schema, validate_assignment
from src.vlm.credentials import read_api_key

ENDPOINTS = {
    'main': 'https://www.packyapi.ai/v1',
    'global': 'https://cf.api.fan/v1',
    'optimized': 'https://slb-v1.api.fan/v1',
}
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / 'configs' / 'vlm.json'


class CompatibleAPIError(RuntimeError):
    """Credential-free error safe for navigation logs."""


def normalize_base_url(value):
    parsed = urlsplit(value.strip())
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('API base URL must be HTTPS without credentials, query or fragment')
    path = parsed.path.rstrip('/')
    if path.endswith(('/chat/completions', '/responses', '/models')):
        raise ValueError('Supply the API base URL ending in /v1, not a method URL')
    return urlunsplit((parsed.scheme, parsed.netloc, path or '/v1', '', ''))


def load_vlm_settings(path=DEFAULT_CONFIG_PATH):
    """Load shared settings relative to the repository, never the working directory."""
    defaults = dict(backend='openai', endpoint='global', base_url=None, model=None,
                    key_env='VLM_API_KEY', api_mode=None, response_format='json_schema',
                    timeout=120, max_tokens=4096, reasoning_effort='low')
    try:
        supplied = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise ValueError('Cannot read VLM config; check configs/vlm.json exists and contains valid JSON') from None
    if not isinstance(supplied, dict) or set(supplied) - set(defaults):
        raise ValueError('VLM config must contain only supported settings; use environment variables or vlm.secrets.json for keys')
    values = {**defaults, **supplied}
    choices = dict(backend=('openai', 'codex', 'compatible', 'codex_api'), endpoint=tuple(ENDPOINTS),
                   reasoning_effort=('low', 'medium', 'high'),
                   api_mode=(None, 'responses', 'chat_completions'),
                   response_format=('json_schema', 'json_object', 'text'))
    for name, allowed in choices.items():
        if values[name] not in allowed:
            raise ValueError(f'Invalid VLM config setting: {name}')
    for name in ('base_url', 'model'):
        value = values[name]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f'VLM config {name} must be a nonempty string or null')
    if values['base_url'] is not None:
        normalize_base_url(values['base_url'])
    if not isinstance(values['key_env'], str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', values['key_env']):
        raise ValueError('VLM config key_env must be an environment variable name')
    if type(values['timeout']) not in (int, float) or not math.isfinite(values['timeout']) or values['timeout'] <= 0:
        raise ValueError('VLM config timeout must be a finite positive number')
    if type(values['max_tokens']) is not int or values['max_tokens'] < 1:
        raise ValueError('VLM config max_tokens must be a positive integer')
    return values


@dataclass(frozen=True)
class APIConfig:
    endpoint: str = 'global'
    base_url: str = None
    model: str = None
    key_env: str = 'VLM_API_KEY'
    api_mode: str = None
    response_format: str = 'json_schema'
    timeout: float = 120
    max_tokens: int = 4096
    reasoning_effort: str = 'low'

    @classmethod
    def from_file(cls, path=DEFAULT_CONFIG_PATH, **overrides):
        values = load_vlm_settings(path)
        values.pop('backend')
        # A selected endpoint must not be silently superseded by a stale URL env var.
        if values['base_url'] is None:
            values['base_url'] = ENDPOINTS[overrides.get('endpoint', values['endpoint'])]
        values.update(overrides)
        return cls(**values)

    def resolved_url(self):
        if self.endpoint not in ENDPOINTS:
            raise ValueError('Unknown VLM endpoint preset')
        return normalize_base_url(self.base_url or os.environ.get('VLM_BASE_URL') or ENDPOINTS[self.endpoint])

    def resolved_model(self):
        model = self.model or os.environ.get('VLM_MODEL')
        if not model or not model.strip():
            raise ValueError('Set VLM_MODEL or --vlm_model to a model available to your token')
        return model.strip()

    def resolved_mode(self):
        mode = self.api_mode or os.environ.get('VLM_API_MODE') or 'responses'
        if mode not in ('responses', 'chat_completions'):
            raise ValueError('VLM_API_MODE must be responses or chat_completions')
        return mode


def create_client(config, *, transport=None):
    from openai import OpenAI
    import httpx
    key = read_api_key(config.key_env)
    if not key:
        raise CompatibleAPIError(f'Missing API key: set {config.key_env} in configs/vlm.secrets.json or the environment')
    if config.timeout <= 0 or config.max_tokens < 1:
        raise ValueError('Timeout and max tokens must be positive')
    # No cross-host redirects, automatic endpoint failover or SDK retries.
    return OpenAI(api_key=key.strip(), base_url=config.resolved_url(), timeout=config.timeout,
                  max_retries=0, http_client=httpx.Client(transport=transport, follow_redirects=False))


def response_input(messages):
    result = []
    for message in messages:
        content = message['content']
        if isinstance(content, str):
            content = [{'type': 'input_text', 'text': content}]
        else:
            converted = []
            for part in content:
                if part['type'] == 'text':
                    converted.append({'type': 'input_text', 'text': part['text']})
                elif part['type'] == 'image_url':
                    url = part['image_url']['url']
                    if not url.startswith(('data:image/png;base64,', 'data:image/jpeg;base64,')):
                        raise ValueError('Use inline PNG/JPEG image inputs')
                    converted.append({'type': 'input_image', 'image_url': url})
                else:
                    raise ValueError('Unsupported input content type')
            content = converted
        result.append({'role': message['role'], 'content': content})
    return result


def request_assignment(messages, *, config, num_agents, frontier_ids, transport=None):
    schema = assignment_schema(num_agents, frontier_ids)
    model, mode = config.resolved_model(), config.resolved_mode()
    if config.response_format not in ('json_schema', 'json_object', 'text'):
        raise ValueError('Unsupported response format')
    # Also validates image URLs for Chat Completions, without changing its input.
    converted = response_input(messages)
    prompt = 'Return only one JSON object matching this schema: ' + json.dumps(schema)
    started = time.monotonic()
    import openai
    try:
        with create_client(config, transport=transport) as client:
            if mode == 'responses':
                fmt = {'type': config.response_format}
                if config.response_format == 'json_schema':
                    fmt.update(name='frontier_assignment', strict=True, schema=schema)
                response = client.responses.create(model=model,
                    input=[{'role': 'system', 'content': prompt}, *converted],
                    text={'format': fmt}, max_output_tokens=config.max_tokens, store=False)
                if response.status != 'completed':
                    raise CompatibleAPIError('Provider response was incomplete or failed')
                if any(item.type not in ('message', 'reasoning') for item in response.output):
                    raise CompatibleAPIError('Provider returned unexpected tool activity')
                content = response.output_text
                usage = response.usage
            else:
                kwargs = {}
                if config.response_format == 'json_schema':
                    kwargs['response_format'] = {'type': 'json_schema', 'json_schema': {
                        'name': 'frontier_assignment', 'strict': True, 'schema': schema}}
                elif config.response_format == 'json_object':
                    kwargs['response_format'] = {'type': 'json_object'}
                response = client.chat.completions.create(model=model,
                    messages=[{'role': 'system', 'content': prompt}, *messages],
                    max_completion_tokens=config.max_tokens, **kwargs)
                if not response.choices or response.choices[0].finish_reason != 'stop':
                    raise CompatibleAPIError('Provider response was empty or truncated')
                message = response.choices[0].message
                if message.refusal or message.tool_calls:
                    raise CompatibleAPIError('Provider refused or returned an unexpected tool call')
                content, usage = message.content, response.usage
    except openai.APIStatusError as error:
        # Provider bodies may echo request headers; never log their body/string.
        raise CompatibleAPIError(f'Provider HTTP {error.status_code}; check endpoint, token group, model and API mode') from None
    except openai.APIConnectionError:
        raise CompatibleAPIError('Provider connection or timeout error') from None
    except openai.APIError:
        raise CompatibleAPIError('Provider returned an unsupported API response') from None
    key = read_api_key(config.key_env)
    if key and content and key in content:
        raise CompatibleAPIError('Provider output echoed credential material; output discarded')
    try:
        decision = validate_assignment(json.loads(content), num_agents, frontier_ids)
    except (ValueError, TypeError, RuntimeError):
        raise CompatibleAPIError('Provider returned invalid JSON or an unavailable frontier') from None
    return {'decision': decision, 'backend': 'compatible', 'base_url': config.resolved_url(),
            'api_mode': mode, 'model_requested': model, 'response_format': config.response_format,
            'wall_seconds': time.monotonic() - started,
            'usage': usage.model_dump(mode='json') if usage else None}
