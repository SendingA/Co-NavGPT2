"""Use the official Codex runtime with the configured third-party API key."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from src.vlm.compatible_api import CompatibleAPIError, response_input
from src.vlm.codex_client import DEFAULT_PYTHON, assignment_schema, validate_assignment
from src.vlm.credentials import read_api_key

WORKER = Path(__file__).with_name('codex_api_worker.py')


def request_assignment(messages, *, config, num_agents, frontier_ids, sdk_python=None):
    assignment_schema(num_agents, frontier_ids)
    converted = response_input(messages)
    if config.resolved_mode() != 'responses' or config.response_format != 'json_schema':
        raise ValueError('codex_api requires responses and json_schema')
    if config.reasoning_effort not in ('low', 'medium', 'high'):
        raise ValueError('Unsupported Codex API reasoning effort')
    config.resolved_url()
    config.resolved_model()
    if config.timeout <= 0:
        raise ValueError('Timeout must be positive')
    key = read_api_key(config.key_env)
    if not key:
        raise CompatibleAPIError('Missing configured VLM API key')
    executable = Path(sdk_python or DEFAULT_PYTHON).expanduser()
    if not executable.is_file():
        raise CompatibleAPIError('Codex SDK Python is missing; follow docs/codex_vlm_sdk.md')
    env = os.environ.copy()
    for name in ('OPENAI_API_KEY', 'CODEX_API_KEY'):
        env.pop(name, None)
    env['VLM_CODEX_PROVIDER_KEY'] = key
    request = dict(messages=converted, config={**asdict(config), 'model':config.resolved_model(),
                   'base_url':config.resolved_url()}, num_agents=num_agents, frontier_ids=frontier_ids)
    started = time.monotonic()
    proc = subprocess.Popen([str(executable), str(WORKER)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=env, start_new_session=True)
    try:
        stdout, _ = proc.communicate(json.dumps(request), timeout=config.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
        raise CompatibleAPIError('Codex API request timed out; no decision returned') from None
    # Never forward runtime stderr, raw provider errors, or echoed credentials.
    if key in stdout:
        raise CompatibleAPIError('Codex API output echoed credential material; discarded')
    try:
        result = json.loads(stdout)
    except (ValueError, TypeError):
        raise CompatibleAPIError('Codex API worker returned no valid JSON') from None
    if proc.returncode or not isinstance(result, dict) or not result.get('ok'):
        raise CompatibleAPIError('Codex API request failed; check model access, service and SDK')
    try:
        validate_assignment(result['decision'], num_agents, frontier_ids)
    except (KeyError, ValueError, RuntimeError, TypeError):
        raise CompatibleAPIError('Codex API returned an invalid frontier assignment') from None
    return {**result, 'backend':'codex_api', 'base_url':config.resolved_url(),
            'api_mode':'responses', 'model_requested':config.resolved_model(),
            'response_format':'json_schema', 'wall_seconds':time.monotonic()-started}
