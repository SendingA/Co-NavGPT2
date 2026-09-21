"""Python 3.9-compatible JSON bridge to the isolated official Codex SDK."""
import base64
import json
import os
from pathlib import Path
import signal
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = ROOT / '.venv/codex-sdk/bin/python'
WORKER = ROOT / 'src/vlm/codex_sdk_worker.py'


class CodexVLMError(RuntimeError):
    pass


def assignment_schema(num_agents, frontier_ids):
    if not isinstance(num_agents, int) or isinstance(num_agents, bool) or num_agents < 1:
        raise ValueError('num_agents must be a positive integer')
    if not frontier_ids or any(not isinstance(x, str) for x in frontier_ids) or len(set(frontier_ids)) != len(frontier_ids):
        raise ValueError('frontier_ids must be unique nonempty strings')
    fields = {f'robot_{i}': {'type': 'string', 'enum': frontier_ids} for i in range(num_agents)}
    fields['reason'] = {'type': 'string'}
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def validate_assignment(value, num_agents, frontier_ids):
    schema = assignment_schema(num_agents, frontier_ids)
    if not isinstance(value, dict) or set(value) != set(schema['required']):
        raise CodexVLMError('Decision keys do not match the requested robot set')
    if not isinstance(value['reason'], str):
        raise CodexVLMError('Decision reason must be a string')
    for i in range(num_agents):
        if value[f'robot_{i}'] not in frontier_ids:
            raise CodexVLMError('Decision refers to an unavailable frontier')
    return value


def image_data_url(path):
    path = Path(path)
    mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg'}.get(path.suffix.lower())
    if mime is None:
        raise ValueError('Only PNG and JPEG images are supported')
    return 'data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def call_worker(request=None, *, sdk_python=None, timeout=180, doctor=False):
    executable = Path(sdk_python or DEFAULT_PYTHON).expanduser()
    if not executable.is_file():
        raise CodexVLMError('Codex SDK Python is missing; follow docs/codex_vlm_sdk.md')
    if timeout <= 0:
        raise ValueError('timeout must be positive')
    command = [str(executable), str(WORKER)] + (['--doctor'] if doctor else [])
    env = os.environ.copy()
    # Use the existing Codex account session, never a supplied Platform API key.
    for key in ('OPENAI_API_KEY', 'CODEX_API_KEY'):
        env.pop(key, None)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=env,
                               cwd=str(ROOT), start_new_session=True)
    try:
        stdout, _stderr = process.communicate(json.dumps(request), timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
        raise CodexVLMError('Codex SDK request timed out; no decision returned') from None
    try:
        result = json.loads(stdout)
    except (ValueError, TypeError):
        raise CodexVLMError('Codex SDK worker failed without a valid JSON response') from None
    if process.returncode or not result.get('ok'):
        raise CodexVLMError(result.get('error', 'Codex SDK request failed'))
    return result


def decide(*, prompt, images, num_agents, frontier_ids, model=None, effort='medium', sdk_python=None, timeout=180):
    assignment_schema(num_agents, frontier_ids)
    if not isinstance(prompt, str) or not prompt.strip() or not images:
        raise ValueError('A prompt and at least one image are required')
    result = call_worker({'prompt': prompt, 'images': images, 'num_agents': num_agents,
                          'frontier_ids': frontier_ids, 'model': model, 'effort': effort},
                         sdk_python=sdk_python, timeout=timeout)
    validate_assignment(result['decision'], num_agents, frontier_ids)
    return result
