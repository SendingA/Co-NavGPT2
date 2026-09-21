#!/usr/bin/env python3
"""Isolated SDK worker using custom-provider key auth, never ChatGPT auth."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.vlm.codex_client import assignment_schema
from src.vlm.codex_sdk_worker import INSTRUCTIONS, OVERRIDES, check_result


def provider_overrides(config):
    provider = 'navigation_vlm'
    return (*OVERRIDES, f'model_provider="{provider}"',
            f'model={json.dumps(config["model"])}',
            f'model_providers.{provider}.name="Navigation VLM API"',
            f'model_providers.{provider}.base_url={json.dumps(config["base_url"])}',
            f'model_providers.{provider}.env_key="VLM_CODEX_PROVIDER_KEY"',
            f'model_providers.{provider}.wire_api="responses"',
            f'model_providers.{provider}.requires_openai_auth=false',
            f'model_providers.{provider}.request_max_retries=0',
            f'model_providers.{provider}.stream_max_retries=0')


def run(request):
    from openai_codex import Codex, CodexConfig, TextInput, ImageInput, ApprovalMode, Sandbox
    if not os.environ.get('VLM_CODEX_PROVIDER_KEY'):
        raise ValueError('Missing provider key')
    config = request['config']
    schema = assignment_schema(request['num_agents'], request['frontier_ids'])
    inputs, image_count = [], 0
    for message in request['messages']:
        for part in message['content']:
            if part['type'] == 'input_text':
                inputs.append(TextInput(f"{message['role']}: {part['text']}"))
            elif part['type'] == 'input_image':
                inputs.append(ImageInput(url=part['image_url']))
                image_count += 1
            else:
                raise ValueError('Unsupported input type')
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='vlm-api-input-') as cwd:
        with Codex(CodexConfig(cwd=cwd, config_overrides=provider_overrides(config))) as client:
            thread = client.thread_start(model=config['model'], model_provider='navigation_vlm',
                cwd=cwd, sandbox=Sandbox.read_only, approval_mode=ApprovalMode.deny_all,
                ephemeral=True, base_instructions=INSTRUCTIONS, developer_instructions=INSTRUCTIONS)
            result = thread.run(inputs, output_schema=schema, effort=config['reasoning_effort'])
            decision = check_result(result, request)
            return dict(ok=True, decision=decision, auth_type='custom_provider_api_key',
                        sdk_version=version('openai-codex'), runtime_version=version('openai-codex-cli-bin'),
                        image_count=image_count, tool_item_types=[], effort=config['reasoning_effort'],
                        max_tokens_enforced=False, worker_wall_seconds=time.monotonic()-started,
                        usage=result.usage.model_dump(mode='json') if result.usage else None)


if __name__ == '__main__':
    try:
        result = run(json.load(sys.stdin))
    except Exception as error:
        # Provider or SDK errors may echo credentials; keep only the exception type.
        print(json.dumps({'ok':False, 'error_type':type(error).__name__}))
        sys.exit(1)
    print(json.dumps(result, ensure_ascii=False))
